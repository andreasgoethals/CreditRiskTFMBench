"""Content fingerprints for portable campaign files and runtime images."""

import hashlib


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# These source changes preserve fits for the existing curve roster.
# Linux and Windows checkouts can use different line endings.
_COMPATIBLE_CURVE_DIGESTS = {
    # Curve fits bypass fold evaluation and disable HPO and threshold tuning.
    "45a1230c5b56066bd2a036a3c52a606507881a87d169bf0b1cf170ed8e50d50e": "a21744fbe74b6bc4524b565fcd7523b5b7cc45c56d9d0dd1f60b8bf2a6fc2fc7",
    "c07f7b5ada86d5d50e64e6799017af50b8c24978d535cf85987c12499657c389": "673bd56ce257149cfd46e0c695af4676a8eb4d92767960ddbb333858dc736c96",
    # The SQLite runner changes only persistence. Keep the existing LF and CRLF fit identities.
    "194ff0fdc2a075ed951d0642c9695438961cbff35e96bfee8e46cf4527ba85af": "8ee59211579d722f03d0a69ad6128e0d66dceaca9cc7582d667db18e808ad08b",
    "b64459d31357b1190f924027e0250ecbd5050368b2d152ad533ae5edcbc90543": "3fba56ec0be486f5ff87fec97759570e875756cc6fbe84f1d6ceae5cde0daabb",
    "101b505321304571ab3847bc52275ea26d8327f28b4e131f4e79c92bba9badd9": "33086ad94c4e3bee832a778996f4586b995df4e89bcd7754b65a9af699a59170",
    "1a2e7693329cec0bd86dfd097d92c40bdd902ee2de817091c0560014a65ef6a0": "f0d8897f5091f8f2fb18df9f5e50954e8dbc47a2bf6766bb23481c0e935289f7",
    "584a890809d73e0b1e213c999cdc552a0c5a78ab8898a2effd4a91d84ae5595b": "cba91985a7f665905ca9147521db0019c2b2707a4924ef89e443d9e98b8776e8",
    "f562a576e7c7694e98faffee50ae886458ba709a85c4ac2845719aadb32b539d": "19918bbb87a8ef15d6bafa5e21aeba6540cad47b55f2ef710faf3fb7788a49e8",
    "0037ce2455418c8c790c37d97c51808d52e55a7e278364aae1d03b60acca718e": "cba91985a7f665905ca9147521db0019c2b2707a4924ef89e443d9e98b8776e8",
    "9fc4dd8dc0a5f6bc0e96283b30414bd412d6875f57a50fe32d53f9a4bfd41518": "33086ad94c4e3bee832a778996f4586b995df4e89bcd7754b65a9af699a59170",
    "e8e5db19511241c109d269b3ca5e62211e4fb27a679b29e5b98bfb12760d5ebf": "f0d8897f5091f8f2fb18df9f5e50954e8dbc47a2bf6766bb23481c0e935289f7",
    "504430ea4d51cd80ecb5bd74c0457d1e415f8efd1c74c39b0fd51e908b1aed17": "19918bbb87a8ef15d6bafa5e21aeba6540cad47b55f2ef710faf3fb7788a49e8",
    "265f951a6b20993c97ad9fdeeb97d8258207ec7cc840a6c92dc927b6b4e12cba": "f0d8897f5091f8f2fb18df9f5e50954e8dbc47a2bf6766bb23481c0e935289f7",
    "6742bfe7aaf4caffa9939c60b6ba921ef34895ca417cac77de82808d5b2fa8d9": "19918bbb87a8ef15d6bafa5e21aeba6540cad47b55f2ef710faf3fb7788a49e8",
}


def curve_source_identity(digest):
    return _COMPATIBLE_CURVE_DIGESTS.get(digest, digest)
