//! The web interface: a page that talks to the server's own REST API. Its files are
//! a part of the program, and it loads nothing from anywhere else.

use soyokaze::{Body, Response};

/// A file of the web interface.
pub struct UIFile {
    kind: &'static str,
    /// What the page may do (`Content-Security-Policy`).
    policy: &'static str,
    text: &'static str,
}

impl UIFile {
    /// Scripts, styles and requests of this server only. No page can put this
    /// one in a frame.
    const OWN: &'static str = "default-src 'none'; script-src 'self'; style-src 'self'; \
                               img-src 'self' data: blob:; connect-src 'self'; frame-src 'self'; \
                               base-uri 'none'; form-action 'none'; frame-ancestors 'none'";
    /// For pages that a model wrote: they run by themselves, without an origin, and
    /// reach neither this server nor any other.
    const APART: &'static str = "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; \
                                 style-src 'unsafe-inline'; img-src data: blob:; font-src data:; \
                                 media-src data: blob:; webrtc 'block'; base-uri 'none'; form-action 'none'; \
                                 frame-ancestors 'self'";

    /// The file at `path`, if the interface has one there.
    pub fn at(path: &str) -> Option<UIFile> {
        let (kind, policy, text) = match path {
            "/" => ("text/html; charset=utf-8", UIFile::OWN, include_str!("../ui/index.html")),
            "/ui/app.js" => ("text/javascript; charset=utf-8", UIFile::OWN, include_str!("../ui/app.js")),
            "/ui/markdown.js" => ("text/javascript; charset=utf-8", UIFile::OWN, include_str!("../ui/markdown.js")),
            "/ui/style.css" => ("text/css; charset=utf-8", UIFile::OWN, include_str!("../ui/style.css")),
            "/ui/icon.svg" => ("image/svg+xml", UIFile::OWN, include_str!("../ui/icon.svg")),
            "/ui/preview.html" => ("text/html; charset=utf-8", UIFile::APART, include_str!("../ui/preview.html")),
            _ => return None,
        };
        Some(UIFile { kind, policy, text })
    }

    pub fn response(self) -> Response {
        Response::new(200)
            .with_header("content-type", self.kind)
            .with_header("content-security-policy", self.policy)
            .with_header("x-content-type-options", "nosniff")
            .with_header("referrer-policy", "no-referrer")
            .with_header("x-dns-prefetch-control", "off")
            // (Another version of the program has other files at the same paths.)
            .with_header("cache-control", "no-cache")
            .with_body(Body::Text(self.text.to_string()))
    }
}
