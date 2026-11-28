# Frontend foundation

Reserved for React, TypeScript, and Tailwind CSS. `src/api` owns HTTP integration;
`src/components` holds shared UI, `src/features` holds feature views, and
`src/styles` holds styling. See `../docs/interfaces.md` for planned API contracts.

No package manifest, dependency installation, build setup, or UI implementation is
included yet. Add these with the first frontend feature. Only public configuration
may use `VITE_*` variables; model credentials belong exclusively on the backend.
