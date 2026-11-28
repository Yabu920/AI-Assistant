# Adaptive dashboard

React 19, TypeScript, Tailwind CSS 4, Vite, and Recharts. Requires Node 20.19+.
`src/api` owns typed HTTP integration, `src/components` shared UI, `src/features`
the code workspace and learning views, and `src/styles` responsive styling.

```powershell
npm ci
Copy-Item .env.example .env.local
npm run dev
```

Open `http://127.0.0.1:5173`, with the FastAPI server running at port 8000.
Only public configuration belongs in `VITE_*`; model credentials stay on the backend.
Use `npm run build` for TypeScript checking and a production build, then
`npm run preview` to serve `dist/` locally. The build is not a backend deployment.

`npm run generate:api` regenerates `openapi.json` and `src/api/schema.ts` from
FastAPI; it requires the backend's Python dependencies. These generated snapshots
are committed so a frontend-only build does not require Python. Do not hand-edit
the generated transport types. See [full setup and API behavior](../docs/api.md).

The workspace uses only Docker-tested measured runs. Offline examples are explicitly
simulated, with separate labels, and never update the live learner. Empty, pending,
failed and completed states are supported. Network retries reuse the original
request ID to avoid duplicate rewards. Unknown/incomplete runs are never shown as
successes. Code is rendered as escaped text, without executing it in the browser.
