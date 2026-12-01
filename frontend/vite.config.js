import path from 'node:path'
import {fileURLToPath} from 'node:url'
const root = path.dirname(fileURLToPath(import.meta.url))
const modules = process.env.JUSTICE_BUILD_MODULES || path.join(root, 'node_modules')
export default {
  root, base: './',
  resolve: {alias: {'react-dom': path.join(modules,'react-dom'), react: path.join(modules,'react')}},
  build: {outDir: 'dist', emptyOutDir: true}
}
