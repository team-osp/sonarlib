// SPDX-License-Identifier: GPL-3.0-or-later
#include "net/host_socket.hpp"

#include <climits>
#include <cstring>

#if defined(SL_PLATFORM_WINDOWS)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <mswsock.h>
#include <mstcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace sonar::net {
namespace {

#if defined(SL_PLATFORM_WINDOWS)
using SockLen = int;
using IoSize = int;
constexpr short want_read = POLLRDNORM;
constexpr short want_write = POLLWRNORM;
static_assert(sizeof(HostPollFd) == sizeof(WSAPOLLFD) && offsetof(HostPollFd, revents) == offsetof(WSAPOLLFD, revents));
int last_error() { return WSAGetLastError(); }
bool would_block(int error) { return error == WSAEWOULDBLOCK; }
bool in_progress(int error) { return error == WSAEWOULDBLOCK || error == WSAEINPROGRESS; }
bool interrupted(int error) { return error == WSAEINTR; }
bool address_in_use(int error) { return error == WSAEADDRINUSE || error == WSAEACCES; }
bool no_family(int error) { return error == WSAEAFNOSUPPORT || error == WSAEPFNOSUPPORT; }
constexpr int send_flags = 0;
#else
using SockLen = socklen_t;
using IoSize = size_t;
constexpr short want_read = POLLIN;
constexpr short want_write = POLLOUT;
static_assert(sizeof(HostPollFd) == sizeof(pollfd) && offsetof(HostPollFd, revents) == offsetof(pollfd, revents));
int last_error() { return errno; }
bool would_block(int error) { return error == EAGAIN || error == EWOULDBLOCK; }
bool in_progress(int error) { return error == EINPROGRESS || error == EINTR; }
bool interrupted(int error) { return error == EINTR; }
bool address_in_use(int error) { return error == EADDRINUSE; }
bool no_family(int error) { return error == EAFNOSUPPORT || error == EPFNOSUPPORT; }
#if defined(MSG_NOSIGNAL)
constexpr int send_flags = MSG_NOSIGNAL; // a peer gone raises no SIGPIPE; macOS sets SO_NOSIGPIPE instead
#else
constexpr int send_flags = 0;
#endif
#endif

// The connection error of a host error.
sl_net_error net_error(int error) {
    switch (error) {
#if defined(SL_PLATFORM_WINDOWS)
    case WSAECONNREFUSED: return SL_NET_ERROR_REFUSED;
    case WSAECONNRESET:
    case WSAECONNABORTED:
    case WSAENETRESET: return SL_NET_ERROR_RESET;
    case WSAETIMEDOUT: return SL_NET_ERROR_TIMED_OUT;
    case WSAENETUNREACH:
    case WSAEHOSTUNREACH:
    case WSAENETDOWN:
    case WSAEHOSTDOWN:
    case WSAEADDRNOTAVAIL: return SL_NET_ERROR_UNREACHABLE;
#else
    case ECONNREFUSED: return SL_NET_ERROR_REFUSED;
    case ECONNRESET:
    case ECONNABORTED:
    case EPIPE:
    case ENETRESET: return SL_NET_ERROR_RESET;
    case ETIMEDOUT: return SL_NET_ERROR_TIMED_OUT;
    case ENETUNREACH:
    case EHOSTUNREACH:
    case ENETDOWN:
#if defined(EHOSTDOWN)
    case EHOSTDOWN:
#endif
    case EADDRNOTAVAIL: return SL_NET_ERROR_UNREACHABLE;
#endif
    default: return SL_NET_ERROR_OTHER;
    }
}

SockLen to_sockaddr(const sl_net_addr& addr, sockaddr_storage& storage) {
    std::memset(&storage, 0, sizeof storage);
    if (addr.family == SL_NET_IPV4) {
        auto* in = reinterpret_cast<sockaddr_in*>(&storage);
        in->sin_family = AF_INET;
        in->sin_port = htons(addr.port);
        std::memcpy(&in->sin_addr, addr.bytes, 4);
        return sizeof(sockaddr_in);
    }
    if (addr.family == SL_NET_IPV6) {
        auto* in6 = reinterpret_cast<sockaddr_in6*>(&storage);
        in6->sin6_family = AF_INET6;
        in6->sin6_port = htons(addr.port);
        std::memcpy(&in6->sin6_addr, addr.bytes, 16);
        in6->sin6_scope_id = addr.scope_id;
        return sizeof(sockaddr_in6);
    }
    return 0;
}

bool from_sockaddr(const sockaddr* sa, sl_net_addr& out) {
    out = sl_net_addr{};
    if (sa->sa_family == AF_INET) {
        sockaddr_in in;
        std::memcpy(&in, sa, sizeof in);
        out.family = SL_NET_IPV4;
        out.port = ntohs(in.sin_port);
        std::memcpy(out.bytes, &in.sin_addr, 4);
        return true;
    }
    if (sa->sa_family == AF_INET6) {
        sockaddr_in6 in6;
        std::memcpy(&in6, sa, sizeof in6);
        out.family = SL_NET_IPV6;
        out.port = ntohs(in6.sin6_port);
        std::memcpy(out.bytes, &in6.sin6_addr, 16);
        out.scope_id = in6.sin6_scope_id;
        return true;
    }
    return false;
}

#if defined(SL_PLATFORM_WINDOWS)
SOCKET as_native(HostSocket socket) { return static_cast<SOCKET>(socket); }
#else
int as_native(HostSocket socket) { return socket; }
#endif

void close_native(HostSocket socket) {
#if defined(SL_PLATFORM_WINDOWS)
    closesocket(as_native(socket));
#else
    ::close(socket);
#endif
}

// Non-blocking and closed on exec.
bool make_non_blocking(HostSocket socket) {
#if defined(SL_PLATFORM_WINDOWS)
    u_long on = 1;
    return ioctlsocket(as_native(socket), static_cast<long>(FIONBIO), &on) == 0;
#else
    const int fd_flags = fcntl(socket, F_GETFD);
    if (fd_flags < 0 || fcntl(socket, F_SETFD, fd_flags | FD_CLOEXEC) != 0)
        return false;
    const int fl_flags = fcntl(socket, F_GETFL);
    return fl_flags >= 0 && fcntl(socket, F_SETFL, fl_flags | O_NONBLOCK) == 0;
#endif
}

bool set_int_option(HostSocket socket, int level, int name, int value) {
    return setsockopt(as_native(socket), level, name, reinterpret_cast<const char*>(&value), sizeof value) == 0;
}

IoSize io_size(size_t size) {
#if defined(SL_PLATFORM_WINDOWS)
    return size > static_cast<size_t>(INT_MAX) ? INT_MAX : static_cast<int>(size);
#else
    return size;
#endif
}

} // namespace

bool host_start() {
#if defined(SL_PLATFORM_WINDOWS)
    WSADATA data;
    return WSAStartup(MAKEWORD(2, 2), &data) == 0;
#else
    return true;
#endif
}

void host_stop() {
#if defined(SL_PLATFORM_WINDOWS)
    WSACleanup();
#endif
}

sl_result host_open(sl_net_family family, Kind kind, HostSocket& out) {
    out = no_socket;
    const int af = family == SL_NET_IPV4 ? AF_INET : AF_INET6;
    const int type = kind == Kind::stream ? SOCK_STREAM : SOCK_DGRAM;
    const int protocol = kind == Kind::stream ? IPPROTO_TCP : IPPROTO_UDP;
#if defined(SL_PLATFORM_WINDOWS)
    const SOCKET s = WSASocketW(af, type, protocol, nullptr, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
    if (s == INVALID_SOCKET)
        return no_family(last_error()) ? SL_ERROR_UNSUPPORTED : SL_ERROR_IO;
    const HostSocket socket = static_cast<HostSocket>(s);
#else
    const int socket = ::socket(af, type, protocol);
    if (socket < 0)
        return no_family(last_error()) ? SL_ERROR_UNSUPPORTED : SL_ERROR_IO;
#endif
    bool ok = make_non_blocking(socket);
    if (ok && family == SL_NET_IPV6)
        ok = set_int_option(socket, IPPROTO_IPV6, IPV6_V6ONLY, 1);
#if defined(SO_NOSIGPIPE)
    if (ok)
        ok = set_int_option(socket, SOL_SOCKET, SO_NOSIGPIPE, 1);
#endif
#if defined(SL_PLATFORM_WINDOWS)
    // An ICMP refusal of an earlier datagram would end the next receive with WSAECONNRESET.
    if (ok && kind == Kind::datagram) {
        BOOL report = FALSE;
        DWORD bytes = 0;
        ok = WSAIoctl(as_native(socket), SIO_UDP_CONNRESET, &report, sizeof report, nullptr, 0, &bytes, nullptr,
                      nullptr) == 0;
    }
#endif
    if (!ok) {
        close_native(socket);
        return SL_ERROR_IO;
    }
    out = socket;
    return SL_OK;
}

void host_close(HostSocket socket, bool abort) {
    if (socket == no_socket)
        return;
    if (abort) {
#if defined(SO_LINGER) && !defined(SL_PLATFORM_CONSOLE)
        linger off{};
        off.l_onoff = 1;
        off.l_linger = 0;
        (void)setsockopt(as_native(socket), SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&off), sizeof off);
#endif
    }
    close_native(socket);
}

bool host_set_no_delay(HostSocket socket) { return set_int_option(socket, IPPROTO_TCP, TCP_NODELAY, 1); }

bool host_set_broadcast(HostSocket socket) { return set_int_option(socket, SOL_SOCKET, SO_BROADCAST, 1); }

bool host_set_reuse(HostSocket socket) {
#if defined(SL_PLATFORM_WINDOWS)
    return set_int_option(socket, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
#else
    return set_int_option(socket, SOL_SOCKET, SO_REUSEADDR, 1);
#endif
}

sl_result host_bind(HostSocket socket, const sl_net_addr& local) {
    sockaddr_storage storage;
    const SockLen length = to_sockaddr(local, storage);
    if (bind(as_native(socket), reinterpret_cast<const sockaddr*>(&storage), length) == 0)
        return SL_OK;
    return address_in_use(last_error()) ? SL_ERROR_BUSY : SL_ERROR_IO;
}

sl_result host_listen(HostSocket socket, uint32_t backlog) {
    const int count = backlog > static_cast<uint32_t>(SOMAXCONN) ? SOMAXCONN : static_cast<int>(backlog);
    return listen(as_native(socket), count) == 0 ? SL_OK : SL_ERROR_IO;
}

Io host_connect(HostSocket socket, const sl_net_addr& remote, sl_net_error& error) {
    error = SL_NET_ERROR_NONE;
    sockaddr_storage storage;
    const SockLen length = to_sockaddr(remote, storage);
    if (connect(as_native(socket), reinterpret_cast<const sockaddr*>(&storage), length) == 0)
        return Io::ok;
    const int code = last_error();
    if (in_progress(code))
        return Io::would_block;
    error = net_error(code);
    return Io::failed;
}

Io host_accept(HostSocket listener, HostSocket& out, sl_net_addr& remote) {
    out = no_socket;
    for (;;) {
        sockaddr_storage storage{};
        SockLen length = sizeof storage;
#if defined(SL_PLATFORM_WINDOWS)
        const SOCKET s = accept(as_native(listener), reinterpret_cast<sockaddr*>(&storage), &length);
        const bool got = s != INVALID_SOCKET;
        const HostSocket socket = got ? static_cast<HostSocket>(s) : no_socket;
#else
        const int socket = accept(listener, reinterpret_cast<sockaddr*>(&storage), &length);
        const bool got = socket >= 0;
#endif
        if (!got) {
            const int code = last_error();
            if (interrupted(code))
                continue;
            // A connection reset before it was taken is gone; the next may wait behind it.
            if (net_error(code) == SL_NET_ERROR_RESET)
                continue;
            return would_block(code) ? Io::would_block : Io::failed;
        }
        bool ok = make_non_blocking(socket) && from_sockaddr(reinterpret_cast<const sockaddr*>(&storage), remote);
#if defined(SO_NOSIGPIPE)
        if (ok)
            ok = set_int_option(socket, SOL_SOCKET, SO_NOSIGPIPE, 1);
#endif
        if (!ok) {
            close_native(socket);
            return Io::failed;
        }
        out = socket;
        return Io::ok;
    }
}

Io host_send(HostSocket socket, const void* data, size_t size, size_t& sent, sl_net_error& error) {
    sent = 0;
    error = SL_NET_ERROR_NONE;
    for (;;) {
        const auto n = send(as_native(socket), static_cast<const char*>(data), io_size(size), send_flags);
        if (n >= 0) {
            sent = static_cast<size_t>(n);
            return Io::ok;
        }
        const int code = last_error();
        if (interrupted(code))
            continue;
        if (would_block(code))
            return Io::would_block;
        error = net_error(code);
        return Io::failed;
    }
}

Io host_receive(HostSocket socket, void* buffer, size_t capacity, size_t& received, sl_net_error& error) {
    received = 0;
    error = SL_NET_ERROR_NONE;
    for (;;) {
        const auto n = recv(as_native(socket), static_cast<char*>(buffer), io_size(capacity), 0);
        if (n > 0) {
            received = static_cast<size_t>(n);
            return Io::ok;
        }
        if (n == 0)
            return Io::ended;
        const int code = last_error();
        if (interrupted(code))
            continue;
        if (would_block(code))
            return Io::would_block;
        error = net_error(code);
        return Io::failed;
    }
}

Io host_peek(HostSocket socket, sl_net_error& error) {
    error = SL_NET_ERROR_NONE;
    for (;;) {
        char byte;
        const auto n = recv(as_native(socket), &byte, 1, MSG_PEEK);
        if (n > 0)
            return Io::ok;
        if (n == 0)
            return Io::ended;
        const int code = last_error();
        if (interrupted(code))
            continue;
        if (would_block(code))
            return Io::would_block;
        error = net_error(code);
        return Io::failed;
    }
}

void host_finish(HostSocket socket) {
#if defined(SL_PLATFORM_WINDOWS)
    (void)shutdown(as_native(socket), SD_SEND);
#else
    (void)shutdown(socket, SHUT_WR);
#endif
}

Io host_send_to(HostSocket socket, const sl_net_addr& to, const void* data, size_t size) {
    sockaddr_storage storage;
    const SockLen length = to_sockaddr(to, storage);
    if (size > static_cast<size_t>(INT_MAX))
        return Io::too_big;
    for (;;) {
        const auto n = sendto(as_native(socket), static_cast<const char*>(data), io_size(size), send_flags,
                              reinterpret_cast<const sockaddr*>(&storage), length);
        if (n >= 0)
            return Io::ok;
        const int code = last_error();
        if (interrupted(code))
            continue;
        if (would_block(code))
            return Io::would_block;
#if defined(SL_PLATFORM_WINDOWS)
        if (code == WSAEMSGSIZE)
            return Io::too_big;
        if (code == WSAEACCES)
            return Io::denied;
#else
        if (code == EMSGSIZE)
            return Io::too_big;
        if (code == EACCES)
            return Io::denied;
#endif
        return Io::failed;
    }
}

Io host_receive_from(HostSocket socket, void* buffer, size_t capacity, size_t& received, sl_net_addr& from) {
    received = 0;
    for (;;) {
        sockaddr_storage storage{};
        SockLen length = sizeof storage;
        const auto n = recvfrom(as_native(socket), static_cast<char*>(buffer), io_size(capacity), 0,
                                reinterpret_cast<sockaddr*>(&storage), &length);
        if (n >= 0) {
            received = static_cast<size_t>(n);
            (void)from_sockaddr(reinterpret_cast<const sockaddr*>(&storage), from);
            return Io::ok;
        }
        const int code = last_error();
        if (interrupted(code))
            continue;
        if (would_block(code))
            return Io::would_block;
#if defined(SL_PLATFORM_WINDOWS)
        if (code == WSAEMSGSIZE) { // the buffer filled, the rest of the datagram dropped
            received = capacity;
            (void)from_sockaddr(reinterpret_cast<const sockaddr*>(&storage), from);
            return Io::ok;
        }
        if (code == WSAECONNRESET)
            return Io::refused;
#else
        if (code == ECONNREFUSED)
            return Io::refused;
#endif
        return Io::failed;
    }
}

size_t host_datagram_size(HostSocket socket, void* scratch, size_t capacity) {
    for (;;) {
        sockaddr_storage storage{};
        SockLen length = sizeof storage;
        const auto n = recvfrom(as_native(socket), static_cast<char*>(scratch), io_size(capacity), MSG_PEEK,
                                reinterpret_cast<sockaddr*>(&storage), &length);
        if (n >= 0)
            return static_cast<size_t>(n);
        const int code = last_error();
        if (interrupted(code))
            continue;
#if defined(SL_PLATFORM_WINDOWS)
        if (code == WSAEMSGSIZE)
            return capacity;
#endif
        return 0;
    }
}

sl_net_error host_take_error(HostSocket socket) {
    int code = 0;
    SockLen length = sizeof code;
    if (getsockopt(as_native(socket), SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&code), &length) != 0)
        return SL_NET_ERROR_OTHER;
    return code == 0 ? SL_NET_ERROR_NONE : net_error(code);
}

size_t host_readable(HostSocket socket) {
#if defined(SL_PLATFORM_WINDOWS)
    u_long count = 0;
    return ioctlsocket(as_native(socket), FIONREAD, &count) == 0 ? count : 0;
#elif defined(FIONREAD)
    int count = 0;
    return ioctl(socket, FIONREAD, &count) == 0 && count > 0 ? static_cast<size_t>(count) : 0;
#else
    (void)socket;
    return 0;
#endif
}

bool host_local_addr(HostSocket socket, sl_net_addr& out) {
    sockaddr_storage storage{};
    SockLen length = sizeof storage;
    if (getsockname(as_native(socket), reinterpret_cast<sockaddr*>(&storage), &length) != 0)
        return false;
    return from_sockaddr(reinterpret_cast<const sockaddr*>(&storage), out);
}

bool host_peer_addr(HostSocket socket, sl_net_addr& out) {
    sockaddr_storage storage{};
    SockLen length = sizeof storage;
    if (getpeername(as_native(socket), reinterpret_cast<sockaddr*>(&storage), &length) != 0)
        return false;
    return from_sockaddr(reinterpret_cast<const sockaddr*>(&storage), out);
}

short poll_want(uint32_t events) {
    short want = 0;
    if (events & SL_NET_READABLE)
        want |= want_read;
    if (events & SL_NET_WRITABLE)
        want |= want_write;
    return want;
}

uint32_t poll_got(short revents) {
    uint32_t got = 0;
    if (revents & (POLLERR | POLLHUP | POLLNVAL))
        got |= SL_NET_READABLE | SL_NET_WRITABLE;
    if (revents & want_read)
        got |= SL_NET_READABLE;
    if (revents & want_write)
        got |= SL_NET_WRITABLE;
    return got;
}

bool host_poll(HostPollFd* fds, size_t count, int timeout_ms) {
#if defined(SL_PLATFORM_WINDOWS)
    const int n = WSAPoll(reinterpret_cast<WSAPOLLFD*>(fds), static_cast<ULONG>(count), timeout_ms);
    if (n >= 0)
        return true;
    const int err = WSAGetLastError();
    if (err == WSAEINTR || err == WSAENOTSOCK) {
        // A watched socket closed concurrently on another thread: clear revents so the poller rebuilds its fd list.
        for (size_t i = 0; i < count; ++i)
            fds[i].revents = 0;
        return true;
    }
    return false;
#else
    const int n = poll(reinterpret_cast<pollfd*>(fds), static_cast<nfds_t>(count), timeout_ms);
    return n >= 0 || interrupted(last_error());
#endif
}

uint32_t host_ready_now(HostSocket socket, uint32_t events) {
    HostPollFd fd{};
    fd.fd = socket;
    fd.events = poll_want(events);
    if (!host_poll(&fd, 1, 0))
        return 0;
    return poll_got(fd.revents) & events;
}

bool waker_open(Waker& waker) {
    waker = Waker{};
#if defined(SL_PLATFORM_WINDOWS)
    // A loopback UDP socket connected to itself: a datagram sent to it makes it readable.
    sl_net_addr loopback{};
    loopback.family = SL_NET_IPV4;
    loopback.bytes[0] = 127;
    loopback.bytes[3] = 1;
    HostSocket socket;
    if (host_open(SL_NET_IPV4, Kind::datagram, socket) != SL_OK)
        return false;
    sl_net_addr bound;
    sl_net_error error;
    if (host_bind(socket, loopback) != SL_OK || !host_local_addr(socket, bound) ||
        host_connect(socket, bound, error) != Io::ok) {
        close_native(socket);
        return false;
    }
    waker.read_end = socket;
    waker.write_end = socket;
    return true;
#else
    int ends[2];
    if (pipe(ends) != 0)
        return false;
    if (!make_non_blocking(ends[0]) || !make_non_blocking(ends[1])) {
        ::close(ends[0]);
        ::close(ends[1]);
        return false;
    }
    waker.read_end = ends[0];
    waker.write_end = ends[1];
    return true;
#endif
}

void waker_close(Waker& waker) {
    if (waker.read_end != no_socket)
        close_native(waker.read_end);
    if (waker.write_end != no_socket && waker.write_end != waker.read_end)
        close_native(waker.write_end);
    waker = Waker{};
}

void waker_signal(const Waker& waker) {
    const char byte = 1;
#if defined(SL_PLATFORM_WINDOWS)
    (void)send(as_native(waker.write_end), &byte, 1, 0);
#else
    // A full pipe is already readable, which is all a signal needs.
    while (write(waker.write_end, &byte, 1) < 0 && interrupted(last_error())) {}
#endif
}

void waker_drain(const Waker& waker) {
    char bytes[64];
#if defined(SL_PLATFORM_WINDOWS)
    while (recv(as_native(waker.read_end), bytes, sizeof bytes, 0) > 0) {}
#else
    for (;;) {
        const auto n = read(waker.read_end, bytes, sizeof bytes);
        if (n > 0 || (n < 0 && interrupted(last_error())))
            continue;
        break;
    }
#endif
}

sl_result host_resolve(const char* name, sl_net_family family, sl_net_addr* out, uint32_t capacity, uint32_t& count) {
    count = 0;
    addrinfo hints{};
    hints.ai_family = family == SL_NET_IPV4 ? AF_INET : family == SL_NET_IPV6 ? AF_INET6 : AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM; // one entry for each address, not one for each kind of socket
    addrinfo* found = nullptr;
    const int code = getaddrinfo(name, nullptr, &hints, &found);
    if (code != 0) {
        switch (code) {
        case EAI_NONAME:
#if defined(EAI_NODATA) && EAI_NODATA != EAI_NONAME
        case EAI_NODATA:
#endif
#if defined(EAI_ADDRFAMILY)
        case EAI_ADDRFAMILY:
#endif
            return SL_ERROR_NOT_FOUND;
        default: return SL_ERROR_IO;
        }
    }
    for (const addrinfo* entry = found; entry && count < capacity; entry = entry->ai_next) {
        sl_net_addr addr;
        if (!entry->ai_addr || !from_sockaddr(entry->ai_addr, addr))
            continue;
        addr.port = 0;
        bool seen = false;
        for (uint32_t i = 0; i < count && !seen; ++i)
            seen = out[i].family == addr.family && std::memcmp(out[i].bytes, addr.bytes, sizeof addr.bytes) == 0 &&
                   out[i].scope_id == addr.scope_id;
        if (!seen)
            out[count++] = addr;
    }
    freeaddrinfo(found);
    return count ? SL_OK : SL_ERROR_NOT_FOUND;
}

sl_result host_route_address(sl_net_family family, sl_net_addr& out) {
    out = sl_net_addr{};
    // A documentation address (RFC 5737, RFC 3849), which no host has: the route to it is the default route.
    sl_net_addr probe{};
    probe.family = family;
    probe.port = 9;
    if (family == SL_NET_IPV4) {
        probe.bytes[0] = 192;
        probe.bytes[1] = 0;
        probe.bytes[2] = 2;
        probe.bytes[3] = 1;
    } else {
        probe.bytes[0] = 0x20;
        probe.bytes[1] = 0x01;
        probe.bytes[2] = 0x0d;
        probe.bytes[3] = 0xb8;
        probe.bytes[15] = 1;
    }
    HostSocket socket;
    if (host_open(family, Kind::datagram, socket) != SL_OK)
        return SL_ERROR_NOT_FOUND;
    sl_net_error error;
    const bool routed = host_connect(socket, probe, error) == Io::ok && host_local_addr(socket, out);
    close_native(socket);
    if (!routed) {
        out = sl_net_addr{};
        return SL_ERROR_NOT_FOUND;
    }
    out.port = 0;
    return SL_OK;
}

} // namespace sonar::net
