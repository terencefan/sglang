//! Observe incoming request bytes without buffering or changing frames.
use axum::{body::Body, extract::Request};
use bytes::Bytes;
use http_body::{Body as _, Frame, SizeHint};
use std::{
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    task::{Context, Poll},
    time::Instant,
};

pub(crate) const BYTE_BOUNDS: &[f64] = &[
    1024., 4096., 16384., 65536., 131072., 262144., 524288., 1048576., 2097152., 4194304.,
    8388608., 16777216., 33554432.,
];
#[derive(Clone, Default)]
pub(crate) struct RequestObservation {
    bytes: Arc<AtomicUsize>,
    finished: Arc<Mutex<Option<Instant>>>,
}
impl RequestObservation {
    pub fn prepared(&self, model: &str, streaming: bool) {
        // This runs only after the normal JSON/validation extractor succeeds.
        // Like H200 serve_http, prepare starts after the body has been read.
        if let Some(start) = *self.finished.lock().unwrap() {
            metrics::histogram!("sgl_router_request_body_bytes", "model_id" => model.to_owned(), "is_streaming" => if streaming {"true"} else {"false"})
                .record(self.bytes.load(Ordering::Relaxed) as f64);
            super::stages::observe(
                model,
                "prepare",
                "request",
                streaming,
                start.elapsed().as_secs_f64(),
            );
            // Register the supported retry counter before any retry occurs.
            metrics::counter!("sgl_router_retries_total", "model_id" => model.to_owned())
                .increment(0);
        }
    }
    fn finish(&self) {
        self.finished
            .lock()
            .unwrap()
            .get_or_insert_with(Instant::now);
    }
}
struct ObservedRequestBody {
    inner: Body,
    observation: RequestObservation,
}
impl http_body::Body for ObservedRequestBody {
    type Data = Bytes;
    type Error = axum::Error;
    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        let this = self.get_mut();
        let frame = Pin::new(&mut this.inner).poll_frame(cx);
        if let Poll::Ready(Some(Ok(frame))) = &frame {
            if let Some(bytes) = frame.data_ref() {
                this.observation
                    .bytes
                    .fetch_add(bytes.len(), Ordering::Relaxed);
            }
            if this.inner.is_end_stream() {
                this.observation.finish();
            }
        } else if matches!(frame, Poll::Ready(None)) {
            this.observation.finish();
        }
        frame
    }
    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}
pub(crate) fn wrap(request: Request) -> Request {
    let (mut parts, body) = request.into_parts();
    let observation = RequestObservation::default();
    if body.is_end_stream() {
        observation.finish();
    }
    parts.extensions.insert(observation.clone());
    Request::from_parts(
        parts,
        Body::new(ObservedRequestBody {
            inner: body,
            observation,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::stream;
    #[tokio::test]
    async fn fragmented_and_length_unknown_bodies_preserve_bytes_and_count_exactly() {
        let original = [Bytes::from_static(b"{\"a\":"), Bytes::from_static(b"123}")];
        let request = wrap(Request::new(Body::from_stream(stream::iter(
            original.clone().map(Ok::<_, std::io::Error>),
        ))));
        let observation = request
            .extensions()
            .get::<RequestObservation>()
            .unwrap()
            .clone();
        let bytes = axum::body::to_bytes(request.into_body(), 1024)
            .await
            .unwrap();
        assert_eq!(&bytes[..], b"{\"a\":123}");
        assert_eq!(observation.bytes.load(Ordering::Relaxed), 9);
        assert!(observation.finished.lock().unwrap().is_some());
    }
    #[tokio::test]
    async fn failed_body_is_not_reported_as_prepared() {
        let request = wrap(Request::new(Body::from_stream(stream::iter([Err::<
            Bytes,
            _,
        >(
            std::io::Error::other("failed"),
        )]))));
        let observation = request
            .extensions()
            .get::<RequestObservation>()
            .unwrap()
            .clone();
        assert!(axum::body::to_bytes(request.into_body(), 1024)
            .await
            .is_err());
        assert!(observation.finished.lock().unwrap().is_none());
    }
}
