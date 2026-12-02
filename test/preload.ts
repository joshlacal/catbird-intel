// Ensure loopback HTTP test servers bypass any ambient HTTP_PROXY during `bun test`.
const existing = process.env.NO_PROXY ?? process.env.no_proxy ?? "";
if (!existing.includes("127.0.0.1")) {
  const next = existing ? `${existing},127.0.0.1,localhost` : "127.0.0.1,localhost";
  process.env.NO_PROXY = next;
  process.env.no_proxy = next;
}
