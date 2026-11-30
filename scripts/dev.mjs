import { spawn } from "node:child_process";

const children = [
  spawn(
    "uv",
    [
      "run",
      "--project",
      "backend",
      "uvicorn",
      "app.server:app",
      "--app-dir",
      "backend",
      "--host",
      "127.0.0.1",
      "--port",
      "8000",
    ],
    { stdio: "inherit" }
  ),
  spawn("npm", ["run", "dev", "--prefix", "frontend"], { stdio: "inherit" }),
];

function shutdown(signal) {
  for (const child of children) {
    if (!child.killed) {
      child.kill(signal);
    }
  }
}

process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));

for (const child of children) {
  child.on("exit", (code) => {
    if (code && code !== 0) {
      shutdown("SIGTERM");
      process.exit(code);
    }
  });
}
