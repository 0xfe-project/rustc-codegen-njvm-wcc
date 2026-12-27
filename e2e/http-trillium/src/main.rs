use trillium::{Conn, Handler};
use trillium_client::Client;
use trillium_smol::async_net::TcpListener;
use trillium_smol::ClientConfig;

fn app() -> impl Handler {
    |conn: Conn| async move {
        let path = conn.path().to_string();
        match path.as_str() {
            "/ping" => conn.ok("pong-from-trillium-wcc"),
            "/echo" => {
                let mut conn = conn;
                let body = conn.request_body_string().await.unwrap_or_default();
                conn.ok(format!("echo:{body}"))
            }
            _ => conn.with_status(404).with_body("not-found"),
        }
    }
}

fn main() {
    smol::block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let port = listener.local_addr().unwrap().port();

        let handle = trillium_smol::config()
            .with_prebound_server(listener)
            .spawn(app());

        handle.info().await;

        let client = Client::new(ClientConfig::default());
        let base = format!("http://127.0.0.1:{port}");

        let mut get_conn = client.get(format!("{base}/ping")).await.expect("GET /ping");
        assert_eq!(get_conn.status().unwrap(), 200);
        let get_body = get_conn.response_body().read_string().await.unwrap();
        assert_eq!(get_body, "pong-from-trillium-wcc");

        let mut post_conn = client
            .post(format!("{base}/echo"))
            .with_body("hello-wcc-njvm")
            .await
            .expect("POST /echo");
        assert_eq!(post_conn.status().unwrap(), 200);
        let post_body = post_conn.response_body().read_string().await.unwrap();
        assert_eq!(post_body, "echo:hello-wcc-njvm");

        let miss_conn = client
            .get(format!("{base}/missing"))
            .await
            .expect("GET /missing");
        assert_eq!(miss_conn.status().unwrap(), 404);

        handle.shut_down().await;
        println!("TRILLIUM_E2E_PASS port={port} get={get_body} post={post_body}");
    });
}
