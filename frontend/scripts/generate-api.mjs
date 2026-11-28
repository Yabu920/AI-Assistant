import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const schema = path.join(root, 'openapi.json');
const exportResult = spawnSync(process.env.PYTHON || 'python', ['-m', 'assistant.api.export_schema', schema], {
  cwd: root, env: { ...process.env, PYTHONPATH: path.resolve(root, '../backend/src') }, stdio: 'inherit',
});
if (exportResult.status !== 0) process.exit(exportResult.status || 1);
const types = spawnSync(process.execPath, [path.join(root, 'node_modules/openapi-typescript/bin/cli.js'),
  schema, '-o', path.join(root, 'src/api/schema.ts')], { cwd: root, stdio: 'inherit' });
process.exit(types.status || 0);
