"""Minimal file chooser fixture. Run only under a private dbus-run-session."""

import os
from pathlib import Path

import dbus
import dbus.service
from dbus.mainloop.glib import DBusGMainLoop
from gi.repository import GLib

BASE = "/org/freedesktop/portal/desktop"
CHOOSER = "org.freedesktop.portal.FileChooser"


class Request(dbus.service.Object):
    @dbus.service.signal("org.freedesktop.portal.Request", signature="ua{sv}")
    def Response(self, status, results):
        pass


class Portal(dbus.service.Object):
    @dbus.service.method(
        "org.freedesktop.DBus.Properties", in_signature="ss", out_signature="v"
    )
    def Get(self, interface, name):
        if interface == CHOOSER and name == "version":
            return dbus.UInt32(4)
        raise dbus.DBusException("Unsupported property")

    @dbus.service.method(
        CHOOSER, in_signature="ssa{sv}", out_signature="o", sender_keyword="sender"
    )
    def OpenFile(self, parent, title, options, sender):
        identifier = sender[1:].replace(".", "_")
        path = f"{BASE}/request/{identifier}/{options['handle_token']}"
        request = Request(self.connection, path)
        root = Path(os.environ["AXON_CHOOSER_DIR"])
        if options.get("directory"):
            assert not options.get("multiple")
            result = root
        else:
            assert options.get("multiple")
            result = root / "README.md"
        print(f"Chooser received {title}", flush=True)
        GLib.timeout_add(
            80,
            request.Response,
            0,
            {"uris": dbus.Array([result.as_uri()], signature="s")},
        )
        return path


if __name__ == "__main__":
    DBusGMainLoop(set_as_default=True)
    connection = dbus.SessionBus()
    name = dbus.service.BusName(
        "org.freedesktop.portal.Desktop", connection, do_not_queue=True
    )
    portal = Portal(name, BASE)
    Path(os.environ["AXON_CHOOSER_DIR"], "ready").touch()
    GLib.MainLoop().run()
