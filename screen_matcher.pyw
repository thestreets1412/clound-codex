import pystray
from PIL import Image, ImageDraw

from screen_matcher import ScreenMonitor


def main():
    monitor = ScreenMonitor()

    def start_monitoring(icon, item):
        monitor.start()

    def exit_app(icon, item):
        try:
            monitor.stop()
        finally:
            icon.stop()

    image = Image.new("RGBA", (64, 64), "#17334d")
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 14, 53, 45), outline="white", width=4)
    draw.line((22, 51, 42, 51), fill="white", width=4)
    menu = pystray.Menu(pystray.MenuItem("Start monitoring", start_monitoring),
                        pystray.MenuItem("Exit", exit_app))
    icon = pystray.Icon("screen_matcher", image, "Screen Matcher", menu)
    try:
        icon.run()
    finally:
        monitor.stop()


if __name__ == "__main__":
    main()
