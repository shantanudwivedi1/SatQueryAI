import { useEffect, useRef, useState } from 'react'

import { HealthBadge } from '@/components/HealthBadge'
import { ImagePanel } from '@/components/ImagePanel'
import { ResultPanel } from '@/components/ResultPanel'
import { UserMenu } from '@/components/UserMenu'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import {
  analyzeImage,
  ApiError,
  validateImage,
  type AnalyzeResponse,
  type ImageOptions,
  type RequestedTask,
  type ValidationResponse,
} from '@/lib/api'

const NO_OPTIONS: ImageOptions = { benchmarkMode: false, modality: null }

function message(err: unknown): string {
  return err instanceof ApiError ? err.message : 'Something went wrong while talking to the backend.'
}

function isAbort(err: unknown): boolean {
  return err instanceof DOMException && err.name === 'AbortError'
}

export default function App() {
  const [file, setFile] = useState<File | null>(null)
  const [options, setOptions] = useState<ImageOptions>(NO_OPTIONS)
  const [validation, setValidation] = useState<ValidationResponse | null>(null)
  const [validating, setValidating] = useState(false)
  const [validationError, setValidationError] = useState<string | null>(null)

  const [query, setQuery] = useState('')
  const [task, setTask] = useState<RequestedTask>('auto')
  const [result, setResult] = useState<AnalyzeResponse | null>(null)
  const [analyzeError, setAnalyzeError] = useState<string | null>(null)
  const [analyzing, setAnalyzing] = useState(false)
  const [elapsed, setElapsed] = useState(0)
  const [panelKey, setPanelKey] = useState(0) // remounts the file input on reset

  const analyzeAbort = useRef<AbortController | null>(null)
  const validateAbort = useRef<AbortController | null>(null)

  // Ask the backend to check the image (and render a preview). Called when the file or
  // options change; a newer call cancels an older one still in flight.
  const runValidation = (nextFile: File | null, nextOptions: ImageOptions) => {
    validateAbort.current?.abort()
    setValidation(null)
    setValidationError(null)
    setResult(null)
    setAnalyzeError(null)
    if (!nextFile) {
      setValidating(false)
      return
    }
    const controller = new AbortController()
    validateAbort.current = controller
    setValidating(true)
    // Results of a superseded request (newer file/option, or reset) are ignored.
    const current = () => validateAbort.current === controller
    validateImage(nextFile, nextOptions, controller.signal)
      .then((report) => {
        if (current()) setValidation(report)
      })
      .catch((err) => {
        if (current() && !isAbort(err)) setValidationError(message(err))
      })
      .finally(() => {
        if (validateAbort.current === controller) {
          validateAbort.current = null
          setValidating(false)
        }
      })
  }

  // Seconds counter while the model is working (answers take ~2-30 s on the M1).
  useEffect(() => {
    if (!analyzing) return
    const started = Date.now()
    const timer = window.setInterval(() => setElapsed((Date.now() - started) / 1000), 200)
    return () => window.clearInterval(timer)
  }, [analyzing])

  const chooseFile = (next: File | null) => {
    setFile(next)
    runValidation(next, options)
  }

  const changeOptions = (next: ImageOptions) => {
    setOptions(next)
    runValidation(file, next)
  }

  const needsQuestion = task !== 'caption'
  const canSubmit =
    file !== null &&
    validation?.valid === true &&
    !validating &&
    !analyzing &&
    (!needsQuestion || query.trim().length > 0)

  const submit = async () => {
    if (!file || !canSubmit) return
    const controller = new AbortController()
    analyzeAbort.current = controller
    setAnalyzing(true)
    setElapsed(0)
    setResult(null)
    setAnalyzeError(null)
    try {
      const reply = await analyzeImage(file, query, task, options, controller.signal)
      if (!controller.signal.aborted) setResult(reply) // ignore a reply that arrives after Reset
    } catch (err) {
      if (!controller.signal.aborted && !isAbort(err)) setAnalyzeError(message(err))
    } finally {
      if (analyzeAbort.current === controller) {
        analyzeAbort.current = null
        setAnalyzing(false)
      }
    }
  }

  const reset = () => {
    analyzeAbort.current?.abort()
    analyzeAbort.current = null
    validateAbort.current?.abort()
    validateAbort.current = null
    setFile(null)
    setOptions(NO_OPTIONS)
    setValidation(null)
    setValidating(false)
    setValidationError(null)
    setQuery('')
    setTask('auto')
    setResult(null)
    setAnalyzeError(null)
    setAnalyzing(false)
    setPanelKey((k) => k + 1)
  }

  return (
    <main className="mx-auto flex min-h-svh max-w-6xl flex-col gap-6 p-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold">SatQuery AI</h1>
          <p className="text-sm text-muted-foreground">
            Ask questions about a satellite image, or ask for a description.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <HealthBadge />
          <UserMenu />
        </div>
      </header>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>1. Image</CardTitle>
            <CardDescription>One optical or multispectral image. Two-image and radar analysis come later.</CardDescription>
          </CardHeader>
          <CardContent>
            <ImagePanel
              key={panelKey}
              file={file}
              options={options}
              validation={validation}
              validating={validating}
              validationError={validationError}
              disabled={analyzing}
              onFile={chooseFile}
              onOptions={changeOptions}
            />
          </CardContent>
        </Card>

        <div className="flex flex-col gap-6">
          <Card>
            <CardHeader>
              <CardTitle>2. Request</CardTitle>
              <CardDescription>E.g. “Is there a river?” or “Describe this image”.</CardDescription>
            </CardHeader>
            <CardContent>
              <form
                className="flex flex-col gap-3"
                onSubmit={(e) => {
                  e.preventDefault()
                  void submit()
                }}
              >
                <textarea
                  className="min-h-24 rounded-md border border-input bg-background p-2 text-sm"
                  placeholder={needsQuestion ? 'Type your question…' : 'Optional for descriptions'}
                  value={query}
                  maxLength={2000}
                  disabled={analyzing}
                  onChange={(e) => setQuery(e.target.value)}
                  aria-label="Question or request"
                />
                <div className="flex flex-wrap items-center gap-3 text-sm">
                  <label className="flex items-center gap-2">
                    Task
                    <select
                      className="rounded-md border border-input bg-background px-2 py-1"
                      value={task}
                      disabled={analyzing}
                      onChange={(e) => setTask(e.target.value as RequestedTask)}
                    >
                      <option value="auto">Decide from my text</option>
                      <option value="vqa">Answer a question</option>
                      <option value="caption">Describe the image</option>
                    </select>
                  </label>
                  <div className="ml-auto flex gap-2">
                    <Button type="button" variant="outline" onClick={reset}>
                      Reset
                    </Button>
                    <Button type="submit" disabled={!canSubmit}>
                      {analyzing ? `Analysing… ${elapsed.toFixed(0)} s` : 'Analyse'}
                    </Button>
                  </div>
                </div>
                {!file && <p className="text-xs text-muted-foreground">Choose an image first.</p>}
                {file && validation && !validation.valid && (
                  <p className="text-xs text-muted-foreground">Fix the image problems first.</p>
                )}
                {analyzing && (
                  <p className="text-xs text-muted-foreground">
                    The model runs on this computer; a new image usually takes 10–30 s.
                  </p>
                )}
              </form>
            </CardContent>
          </Card>

          {(result || analyzeError) && (
            <Card>
              <CardHeader>
                <CardTitle>3. Result</CardTitle>
              </CardHeader>
              <CardContent>
                {analyzeError && <p className="text-sm text-destructive">{analyzeError}</p>}
                {result && <ResultPanel result={result} />}
              </CardContent>
            </Card>
          )}
        </div>
      </div>
    </main>
  )
}
