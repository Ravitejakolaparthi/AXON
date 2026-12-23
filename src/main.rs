use gpui_kit::*;
struct Axon;
impl Render for Axon {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .bg(rgb(0x101218))
            .text_color(rgb(0xe6eaf0))
            .child("AXON")
    }
}
fn main() {
    application().run(|cx| {
        cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| Axon))
            .unwrap();
        cx.activate(true);
    });
}
