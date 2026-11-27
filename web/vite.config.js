import { defineConfig } from 'vite'

export default defineConfig({
  publicDir: false,
  build: {
    lib: {
      entry: 'src/main.ts',
      formats: ['es'],
      fileName: 'fluid-grid',
    },
  },
})
