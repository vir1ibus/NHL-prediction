import os
from pathlib import Path

from streamlit.web import cli
from streamlit.web.server import server
from tornado.web import StaticFileHandler

NOT_FOUND = (Path(__file__).resolve().parents[1] / "interface/ice_edge/not_found.html").read_bytes()
PAGES = {"", "match", "model"}


def not_found(handler):
    handler.set_status(404)
    handler.set_header("Cache-Control", "no-store")
    handler.set_header("Content-Type", "text/html; charset=utf-8")
    handler.finish(NOT_FOUND)


class PageHandler(server.StaticFileHandler):
    def validate_absolute_path(self, root, absolute_path):
        if self.path.replace(os.path.sep, "/") in PAGES:
            return super().validate_absolute_path(root, absolute_path)
        # Проверку пути и выдачу файлов оставляем штатному обработчику
        return StaticFileHandler.validate_absolute_path(self, root, absolute_path)

    def write_error(self, status_code, **kwargs):
        if status_code == 404:
            not_found(self)
        else:
            super().write_error(status_code, **kwargs)


class TrailingPage(server.RemoveSlashHandler):
    def get(self, *args, **kwargs):
        if self.request.path.strip("/") in PAGES or self.request.path.startswith(("/_stcore/", "/static/")):
            return super().get(*args, **kwargs)
        not_found(self)

    head = get


if __name__ == "__main__":
    # При переходе по прямой ссылке Streamlit проверяет служебный
    # адрес относительно открытой страницы
    server.HEALTH_ENDPOINT = r"(?:" + server.HEALTH_ENDPOINT + r"|(?:match|model)/_stcore/health)"
    server.HOST_CONFIG_ENDPOINT = r"(?:(?:match|model)/)?" + server.HOST_CONFIG_ENDPOINT
    server.StaticFileHandler = PageHandler
    server.RemoveSlashHandler = TrailingPage
    cli.main()
