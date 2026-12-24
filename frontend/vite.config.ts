import path from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    // "@/components/x" means "src/components/x" (used by shadcn/ui)
    alias: { '@': path.resolve(import.meta.dirname, './src') },
  },
  server: {
    // During development the browser calls /api/... on the Vite server,
    // and Vite forwards it to the FastAPI backend. One origin, so no CORS setup.
    // SATQUERY_API_TARGET overrides the backend address (e.g. when port 8000 is taken).
    proxy: {
      '/api': process.env.SATQUERY_API_TARGET ?? 'http://127.0.0.1:8000',
    },
  },
})
