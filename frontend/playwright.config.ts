import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './e2e',
  workers: 1,
  timeout: 30000,
  use: {
    baseURL: 'http://127.0.0.1:5174',
    channel: process.env.PLAYWRIGHT_CHANNEL || undefined,
    trace: 'retain-on-failure',
  },
  projects: [
    { name: 'desktop', use: { viewport: { width: 1440, height: 1000 } } },
    { name: 'mobile', use: { viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true } },
  ],
  webServer: [
    {
      command: `"${process.env.E2E_PYTHON || 'python'}" -m uvicorn api.main:app --host 127.0.0.1 --port 8012`,
      cwd: '..',
      url: 'http://127.0.0.1:8012/health/live',
      env: { GOOGLE_API_KEY: '', FRONTEND_ORIGINS: 'http://127.0.0.1:5174' },
      timeout: 60000,
    },
    {
      command: 'npm run dev -- --host 127.0.0.1 --port 5174 --strictPort',
      url: 'http://127.0.0.1:5174',
      env: { VITE_API_BASE_URL: 'http://127.0.0.1:8012' },
    },
  ],
});
