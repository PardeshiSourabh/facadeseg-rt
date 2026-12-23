import { defineConfig, devices } from "@playwright/test";

// A browser that is already installed can be used instead of the one Playwright downloads.
const executablePath = process.env.CHROMIUM_PATH;

export default defineConfig({
  testDir: "tests/e2e",
  webServer: {
    command: "python3 -u -m http.server 8799 --bind 127.0.0.1 -d out",
    // Asking the port instead can take minutes where closed ports do not answer, as on WSL.
    wait: { stdout: /Serving HTTP/ },
    stderr: "ignore",
  },
  use: {
    baseURL: "http://127.0.0.1:8799",
    launchOptions: executablePath ? { executablePath } : {},
  },
  projects: [
    { name: "wide", use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 1000 } } },
    { name: "phone", use: { ...devices["Desktop Chrome"], viewport: { width: 390, height: 844 } } },
  ],
});
