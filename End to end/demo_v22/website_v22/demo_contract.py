"""Selection contract shared by HTTP and the worker. Old requests remain compare-all."""
KEYS = ("baseline", "unicount_v2", "thu", "loc", "thuy")
METHODS = ("unicount_v2", "thu", "loc", "thuy", "all")
PROFILES = ("stable", "p23")


def validate_selection(method, profile):
    if method not in METHODS or profile not in PROFILES:
        raise ValueError("Invalid method or native profile")
    if profile != "stable" and method != "unicount_v2":
        raise ValueError("P23 is experimental and available only for UNICOUNT V2")
    return method, profile


def selection(meta):
    return validate_selection(meta.get("selected_method", "all"),
                              meta.get("native_profile", "stable"))


def requested_keys(method):
    validate_selection(method, "stable")
    return KEYS if method == "all" else ("baseline", method)
