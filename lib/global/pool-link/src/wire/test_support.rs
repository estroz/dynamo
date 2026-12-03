// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Loopback QUIC connections for the wire tests. Replaces the `stargate-tls` helpers the nvcf
//! tests used (pool-link does not depend on `stargate-tls`): a self-signed certificate for
//! `stargate`, trusted explicitly by the client.

use std::sync::Arc;

use quinn::Endpoint;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};

/// Client connection, server connection, and both endpoints (kept alive with the connections).
pub(crate) type QuicPair = (quinn::Connection, quinn::Connection, Endpoint, Endpoint);

pub(crate) async fn quic_pair() -> QuicPair {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let certified = rcgen::generate_simple_self_signed(vec!["stargate".to_string()]).unwrap();
    let cert: CertificateDer<'static> = certified.cert.der().clone();
    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(certified.key_pair.serialize_der()));

    let server_config = quinn::ServerConfig::with_single_cert(vec![cert.clone()], key).unwrap();
    let server_endpoint = Endpoint::server(server_config, "127.0.0.1:0".parse().unwrap()).unwrap();
    let server_addr = server_endpoint.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let incoming = server_endpoint.accept().await.unwrap();
        let server_connection = incoming.await.unwrap();
        (server_endpoint, server_connection)
    });

    let mut roots = rustls::RootCertStore::empty();
    roots.add(cert).unwrap();
    let mut client_endpoint = Endpoint::client("127.0.0.1:0".parse().unwrap()).unwrap();
    client_endpoint.set_default_client_config(
        quinn::ClientConfig::with_root_certificates(Arc::new(roots)).unwrap(),
    );
    let client_connection = client_endpoint
        .connect(server_addr, "stargate")
        .unwrap()
        .await
        .unwrap();
    let (server_endpoint, server_connection) = server_task.await.unwrap();

    (
        client_connection,
        server_connection,
        client_endpoint,
        server_endpoint,
    )
}
