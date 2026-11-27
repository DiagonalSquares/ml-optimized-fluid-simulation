import { defineConfig } from 'vite'

export default defineConfig(({ mode }) => ({
  publicDir: false,
  build: mode === 'grid' ? {
    emptyOutDir: false,
    lib: {
      entry: 'src/main.ts',
      formats: ['es'],
      fileName: 'fluid-grid',
    },
  } : {},
}))
