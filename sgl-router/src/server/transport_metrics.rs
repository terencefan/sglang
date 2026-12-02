// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Opt-in, passive SSH socket observations in the router's network namespace.
//! No payloads or process arguments are collected. TCP RTT is not HTTP latency.
use super::metrics::MetricsRegistry;
use std::{sync::Arc, time::Duration};

pub fn spawn(metrics: Arc<MetricsRegistry>) {
    if std::env::var("SGL_ROUTER_OBSERVE_SSH_TRANSPORT").as_deref() != Ok("1") {
        return;
    }
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(5));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            let result = tokio::time::timeout(
                Duration::from_secs(2),
                tokio::process::Command::new("ss")
                    .args(["-tin", "state", "established", "( dport = :22 )"])
                    .kill_on_drop(true)
                    .output(),
            )
            .await;
            let snapshot = match result {
                Ok(Ok(output)) if output.status.success() => {
                    parse(&String::from_utf8_lossy(&output.stdout)).ok()
                }
                _ => None,
            };
            *metrics.ssh_transport.lock() = snapshot.unwrap_or_else(|| "# HELP sgl_router_ssh_sample_success Whether the latest passive ss observation succeeded.\n# TYPE sgl_router_ssh_sample_success gauge\nsgl_router_ssh_sample_success 0\n".into());
        }
    });
}

fn value(line: &str, key: &str) -> Option<f64> {
    line.split_whitespace()
        .find_map(|part| part.strip_prefix(key))?
        .split('/')
        .next()?
        .parse()
        .ok()
        .filter(|n: &f64| n.is_finite() && *n >= 0.)
}
fn gauge(out: &mut String, name: &str, help: &str, value: f64) {
    out.push_str(&format!("# HELP sgl_router_ssh_{name} {help}\n# TYPE sgl_router_ssh_{name} gauge\nsgl_router_ssh_{name} {value}\n"));
}
fn parse(text: &str) -> Result<String, ()> {
    let mut lines = text.lines();
    if !lines
        .next()
        .is_some_and(|line| line.contains("Recv-Q") && line.contains("Send-Q"))
    {
        return Err(());
    }
    let (mut count, mut send, mut recv) = (0., 0., 0.);
    let (mut rtt, mut rto, mut retrans) = (None::<f64>, None::<f64>, None::<f64>);
    for line in lines {
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() >= 4 && fields[0].parse::<u64>().is_ok() && fields[1].parse::<u64>().is_ok()
        {
            recv += fields[0].parse::<f64>().map_err(|_| ())?;
            send += fields[1].parse::<f64>().map_err(|_| ())?;
            count += 1.;
        } else {
            if let Some(x) = value(line, "rtt:") {
                rtt = Some(rtt.unwrap_or(0.).max(x / 1000.));
            }
            if let Some(x) = value(line, "rto:") {
                rto = Some(rto.unwrap_or(0.).max(x / 1000.));
            }
            if let Some(x) = value(line, "bytes_retrans:") {
                retrans = Some(retrans.unwrap_or(0.) + x);
            }
        }
    }
    let mut out = String::new();
    gauge(
        &mut out,
        "sample_success",
        "Whether the latest passive ss observation succeeded.",
        1.,
    );
    gauge(
        &mut out,
        "connections",
        "Established TCP connections to port 22 in this Pod; includes diagnostic SSH connections.",
        count,
    );
    gauge(
        &mut out,
        "send_queue_bytes",
        "Sum of current TCP Send-Q bytes on established port-22 sockets.",
        send,
    );
    gauge(
        &mut out,
        "receive_queue_bytes",
        "Sum of current TCP Recv-Q bytes on established port-22 sockets.",
        recv,
    );
    if let Some(x) = rtt {
        gauge(&mut out, "rtt_seconds", "Maximum kernel-smoothed TCP RTT across SSH sockets, not HTTP or SSH-channel waiting time.", x);
    }
    if let Some(x) = rto {
        gauge(
            &mut out,
            "rto_seconds",
            "Maximum TCP retransmission timeout across SSH sockets.",
            x,
        );
    }
    if let Some(x) = retrans {
        gauge(&mut out, "retransmitted_bytes", "Sum of lifetime retransmitted bytes on currently established SSH sockets; a gauge, not a monotonic counter.", x);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aggregates_sockets_without_exposing_addresses() {
        let input = "Recv-Q Send-Q Local Address:Port Peer Address:Port\n12 34 10.1.1.1:555 10.2.2.2:22\n cubic rto:204 rtt:3.236/3.713 bytes_retrans:218200\n2 5 10.1.1.1:556 10.2.2.2:22\n cubic rto:210 rtt:1.1/0.2 bytes_retrans:7\n";
        let out = parse(input).unwrap();
        assert!(out.contains("sgl_router_ssh_connections 2\n"));
        assert!(out.contains("sgl_router_ssh_send_queue_bytes 39\n"));
        assert!(out.contains("sgl_router_ssh_receive_queue_bytes 14\n"));
        assert!(out.contains("sgl_router_ssh_rtt_seconds 0.003236\n"));
        assert!(out.contains("sgl_router_ssh_retransmitted_bytes 218207\n"));
        assert!(!out.contains("10.1.1.1"));
    }
    #[test]
    fn absent_sockets_do_not_create_zero_rtt() {
        let out = parse("Recv-Q Send-Q Local Address:Port Peer Address:Port\n").unwrap();
        assert!(out.contains("sgl_router_ssh_connections 0\n"));
        assert!(!out.contains("sgl_router_ssh_rtt_seconds"));
        assert!(parse("ss failed").is_err());
    }
}
