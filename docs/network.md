# Network

How the Windows client reaches the GPU server, why it works this way, how to test it with the VPN,
and what to change if a test fails. The message formats are in [protocol.md](protocol.md). The
server-side setup (firewall, TLS, token) is in [deploy/README.md](../deploy/README.md).

## Topology

```
Windows PC (client, maybe with Astrill on)            GPU server, public IP (STANDIN_PUBLIC_IP)
                                                       ┌───────────────────────────────────────────┐
 HTTPS + token ──────────── 443/tcp ──────────────────►│ Caddy ──► orchestrator:8080               │
 (signalling, status,                                  │   (TLS)    (Docker network)               │
  PC folder push)                                      │                                           │
 WebRTC audio/video ── 50000-50100/udp ───────────────►│ orchestrator ICE sockets (published 1:1)  │
                                                       │                                           │
 SSH (admin, keys only) ──── 22/tcp ──────────────────►│ sshd (host)                               │
                                                       │                                           │
                                                       │ vLLM, STT, TTS, embeddings, avatar,       │
                                                       │ SearXNG: Docker network only, no ports    │
                                                       └───────────────────────────────────────────┘
```

- **HTTPS, 443/tcp.** Caddy terminates TLS and proxies to the orchestrator. Every `/api/*` request
  carries `Authorization: Bearer <STANDIN_API_TOKEN>`. The certificate comes from Let's Encrypt when
  `STANDIN_DOMAIN` is set; otherwise Caddy's internal CA issues it for the IP, and the client trusts
  that CA through `STANDIN_TLS_CA`.
- **Media, UDP range.** The orchestrator binds its ICE sockets only inside
  `WEBRTC_PORT_MIN`-`WEBRTC_PORT_MAX`. Docker publishes the range 1:1, and the orchestrator advertises
  `STANDIN_PUBLIC_IP` as its candidate address. The client needs no STUN: its connectivity checks reach
  the public IP directly, and the server learns the client's address from them.
- **Nothing else is published.** The host's ufw and the provider firewall both allow only 22/tcp,
  443/tcp and the UDP range. Docker-published ports bypass ufw, so the compose file itself publishes
  only those two entries, and `deploy/check_m1.sh` verifies it.
- **PC folders** are pushed by the client over HTTPS (protocol.md section 3). The server never connects
  to the PC.

## Why there is no Tailscale

The first design put everything on a Tailscale tailnet. Running Tailscale on the Windows PC breaks
the owner's Astrill VPN, and Astrill has to stay. So the server is reached on its public IP instead,
with the open surface kept small:

- TLS on 443, with a 32-byte token on every API call;
- a fixed UDP range for media;
- key-only SSH.

The transport stays swappable: the section at the end shows how to put a private network back.

## Test plan: Astrill ON and OFF

Run every step twice, first with Astrill off (the baseline), then with Astrill on in the mode the
owner normally uses. If Astrill offers several protocols, repeat the ON run for each one that will
be used in practice. Some VPN protocols carry only TCP, or handle UDP poorly, and that is exactly what
decides whether WebRTC works.

1. **HTTPS and token.** From the PC, open the test page at `https://<server>/`, enter the token, and
   check that the status loads. A TLS error means the CA or the address is wrong (deploy/README.md,
   troubleshooting). A 401 means the token is wrong. This step uses TCP only, so it should pass in
   both runs.
2. **A call from the test page.** Press "Connect and start" and watch:
   - **The connection state:** it should reach `connected` within a few seconds. If it stays at
     `checking` and then turns `failed`, UDP is not getting through.
   - **The ICE details:** the test page's connection details, or `chrome://webrtc-internals` when the
     page runs in Chrome or Edge (`edge://webrtc-internals`). Check the selected candidate pair: the
     remote side should be `STANDIN_PUBLIC_IP` on a port inside the UDP range. Also check the bytes
     sent and received, and the round-trip time. With Astrill on, a much higher RTT than in the OFF
     run is a sign that the media is detoured through the VPN.
   - **Quality:** the bot's voice and the avatar video arrive smoothly, and the latency shown per turn
     is close to the OFF run.
3. **The Windows client.** Start a call with the real client. Its log shows the connection-state
   changes and errors; the status window shows the state and per-turn latency. Run a few turns and check
   the client-measured latency (`client_latency` in protocol.md).
4. **The bench.** `deploy/standin bench` on the server gives the server-side baseline with no VPN in the
   path, so it is the same in both runs. Compare it with the latencies the client reports in each run.
   The difference is the cost of the client's network path.

Record for each run: Astrill on or off and its protocol, the time to `connected`, the selected
candidate pair, the RTT, the median end-of-speech to first bot audio, and any failure.

**Reading the results.**

- **Both runs work:** done; no TURN is needed.
- **OFF works and ON fails at step 2 only:** HTTPS works but UDP does not get through the VPN. First try
  a VPN mode that carries UDP, or Astrill's per-app or per-site exclusion for the client, if the
  Astrill version in use offers it. If neither is acceptable, add TURN (next section).
- **Both fail at step 2:** the UDP range is blocked on the server side. Check the provider firewall,
  `sudo ufw status`, and whether `WEBRTC_PORT_MIN`/`MAX` and `STANDIN_PUBLIC_IP` are current. Then run
  `sudo deploy/check_m1.sh`.

## Fallback: coturn on the same server

Add TURN only if WebRTC fails with Astrill on. TURN relays the media through a server that both ends
can reach, over UDP or, when UDP is blocked, over TCP or TLS. ICE still prefers the direct path: the
relay is used only when the direct candidate pairs fail. So adding it costs nothing in the cases that
already work.

1. **Run coturn** on the GPU server, either from the distribution package or as a container with host
   networking. Sketch of `turnserver.conf`:
   ```
   listening-port=3478
   # tls-listening-port=5349        # TURN over TLS, for VPNs that only pass TLS-looking TCP
   external-ip=<public-ip>/<private-interface-ip>   # 1:1 NAT clouds
   min-port=49160
   max-port=49200                   # relay range; must not overlap WEBRTC_PORT_MIN-MAX
   lt-cred-mech
   user=<TURN_USERNAME>:<TURN_PASSWORD>
   realm=standin
   no-cli
   no-multicast-peers
   denied-peer-ip=10.0.0.0-10.255.255.255
   denied-peer-ip=172.16.0.0-172.31.255.255
   denied-peer-ip=192.168.0.0-192.168.255.255
   ```
   The `denied-peer-ip` lines stop the relay being used to reach private networks. If the relay must
   reach the orchestrator through a private address, allow exactly that one with `allowed-peer-ip`.
2. **Open the ports** in ufw and in the provider firewall:
   - 3478/udp and 3478/tcp;
   - 5349/tcp, only if TLS is enabled;
   - the relay range (49160-49200/udp in the sketch).

   coturn is not a Docker-published service when it runs on the host or with host networking, so ufw
   does filter it.
3. **Set the variables** in the server's `.env`, then run `deploy/standin up`:
   ```
   TURN_URL=turn:<public-ip>:3478?transport=udp
   TURN_USERNAME=...
   TURN_PASSWORD=...
   ```
   The orchestrator then lists the TURN server in `ice_servers` in its `/api/offer` answer
   (protocol.md), and both ends use it. To let the client fall back to TCP, a `turn:...?transport=tcp`
   URL (or `turns:<domain>:5349` with TLS) is the variant to try; check what the orchestrator accepts
   in `TURN_URL` before relying on several URLs.
4. **Check the hairpin.** The relay sends media to the orchestrator's advertised address, which is the
   server's own public IP. On a 1:1-NAT cloud that address is not on any interface, so the packets
   leave the host and must hairpin back through the provider's NAT, which not every provider does.
   This is unverified. If relayed calls fail while TURN allocations succeed (coturn's log), add the
   public IP to the loopback interface (`ip addr add <public-ip>/32 dev lo`). The traffic then stays
   on the host, where Docker's port forwarding applies.
5. **Repeat the test plan.** With Astrill on, the selected candidate pair should now be of type `relay`.
   With Astrill off it should stay direct.

## Re-adding Tailscale or WireGuard later

If a private network becomes possible again (a VPN that coexists with Astrill, or Astrill no longer
needed), the stack changes in a few places and the protocol does not change:

1. **Publish on the private address instead of all interfaces.** In `deploy/docker-compose.yml`, prefix
   both published entries with the private IP: `"<private-ip>:443:443/tcp"` for Caddy, and
   `"<private-ip>:<range>:<range>/udp"` for the orchestrator. Docker then accepts them only on that
   interface.
2. **Advertise the private IP.** Set `STANDIN_PUBLIC_IP` to the server's tailnet or WireGuard address: it
   is simply the address the orchestrator advertises and the name of the internal certificate. Copy the
   new `caddy-root.crt`, or keep using the same one (the CA does not change), and point the client at
   the private address.
3. **Close the public ports.** Remove 443/tcp and the UDP range from the provider firewall. In ufw,
   allow them only on the VPN interface (`ufw allow in on tailscale0 to any port 443 proto tcp`, and
   the same for the UDP range). For Tailscale, also allow the VPN's own port (41641/udp, or none when
   it only uses relays); for WireGuard, its listening port.
4. **Optional: PC pull mode.** With a private path to the PC, the server can pull the allowed folders
   itself instead of waiting for pushes. Set `knowledge.pc_agent.url` in `config/bot.yaml` to the
   client's read-only file agent on the PC's private address. Put the shared `PC_AGENT_TOKEN` in both
   `.env` files (protocol.md section 3). The agent must never listen on a public interface.
5. The API token, TLS and key-only SSH stay as they are. TURN is not needed on a private network.
6. Installing and joining the VPN goes in a new `deploy/setup.sh` step. Pass any auth key through a
   mode-600 temporary file, never on the command line, and keep the VPN's state on the persistent
   volume if the provider wipes the root disk.
