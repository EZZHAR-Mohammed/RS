import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

const target = process.env.API_PROXY || 'http://127.0.0.1:8000'
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: { '/api': target, '/media': target, '/health': target },
  },
  test: { environment: 'jsdom', include: ['tests/*.test.tsx'] },
  build: { chunkSizeWarningLimit: 850 },
})
