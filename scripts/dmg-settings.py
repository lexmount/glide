"""How the disk image looks when it opens (for dmgbuild): Glide, an arrow, Applications."""
app = defines["app"]  # noqa: F821 - given by dmgbuild
format = "UDZO"
files = [app]
symlinks = {"Applications": "/Applications"}
background = defines["background"]  # noqa: F821
window_rect = ((200, 200), (640, 400))
default_view = "icon-view"
show_toolbar = show_sidebar = show_status_bar = show_pathbar = show_tab_view = False
icon_size = 104
text_size = 13
icon_locations = {"Glide.app": (160, 200), "Applications": (480, 200)}
