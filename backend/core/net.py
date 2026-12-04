# backend/core/net.py
# 网络兼容工具：对指定主机强制优先 IPv4 解析。
#
# 背景（2026-10-12 实测）：本机网络 IPv6 不通，但 api.siliconflow.cn 的 DNS 同时返回
# AAAA(IPv6) 与 A(IPv4) 记录。httpcore 1.0.9 同步连接池会先尝试 IPv6 地址并卡满约 60s
# TCP 建连超时才回落 IPv4，导致每个新建到硅基流动的连接冷启动白等 60~90s
# （embedding / rerank 首次调用、SUBQUERY 每路子查询都中招）。
# 修复：对命中的主机名直接用 AF_INET 解析；若该主机无 A 记录（纯 IPv6）则自动回落原解析，
# 不影响其它主机，也不会在未来网络只支持 IPv6 时造成硬故障。

import socket
from typing import Iterable

_orig_getaddrinfo = socket.getaddrinfo
_forced_hosts: set[str] = set()
_installed = False


def prefer_ipv4_for_hosts(hosts: Iterable[str]) -> None:
    """对给定主机名集合启用 IPv4 优先解析（幂等，可多次调用累积主机）。"""
    global _installed
    for h in hosts:
        if h:
            _forced_hosts.add(str(h).lower())
    if _installed:
        return
    _installed = True

    def _gai(host, port=None, family=0, type=0, proto=0, flags=0):
        if host and str(host).lower() in _forced_hosts:
            try:
                return _orig_getaddrinfo(
                    host, port, socket.AF_INET, type, proto, flags)
            except socket.gaierror:
                pass  # 无 IPv4 记录时回落，交给系统默认解析
        return _orig_getaddrinfo(host, port, family, type, proto, flags)

    socket.getaddrinfo = _gai
