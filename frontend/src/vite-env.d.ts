/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Optional backend origin, e.g. "http://192.168.1.20:8000". Empty = use the Vite proxy. */
  readonly VITE_API_BASE?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
