import sys

if sys.platform == "win32":
    # Antivirus and corporate proxies that inspect HTTPS install their root certificate in
    # the Windows store, which Python ignores by default. Use that store (verification stays
    # on). It must run before any HTTP client is created, hence its place in the package init.
    import truststore

    truststore.inject_into_ssl()
