import { useEffect, useRef, useState } from 'react'

import { HealthBadge } from '@/components/HealthBadge'
import { ImagePanel } from '@/components/ImagePanel'
import { PairPanel } from '@/components/PairPanel'
import { ResultPanel } from '@/components/ResultPanel'
import { UserMenu } from '@/components/UserMenu'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import {
  analyzeImage,
  analyzePair,
  ApiError,
  validateImage,
  validatePair,
  type AnalyzeResponse,
  type ImageOptions,
  type Modality,
  type PairMode,
  type RequestedTask,
  type ValidationResponse,
} from '@/lib/api'

const NO_OPTIONS: ImageOptions = { benchmarkMode: false, modality: null }
type Mode = 'single' | PairMode
type PairFiles = [File | null, File | null]
const NO_PAIR: PairFiles = [null, null]
type PairModalities = [Modality | null, Modality | null]
const NO_MODALITIES: PairModalities = [null, null]

const MODE_TEXT = {
  single: {
    tab: 'One image',
    images: 'One optical or multispectral image. Radar needs an optical image too: use “Optical + radar”.',
    request: 'E.g. “Is there a river?” or “Describe this image”.',
    placeholder: 'Type your question…',
    waiting: 'The model runs on this computer; a new image usually takes 10–30 s.',
    examples: [],
  },
  bitemporal: {
    tab: 'Two dates (change)',
    images: 'Two optical images of the same area from different dates.',
    request: 'Ask about the changes between the two dates.',
    placeholder: 'E.g. What changed?',
    waiting: 'Change maps take a few seconds; “What changed?” also runs the model (10–40 s).',
    examples: ['Has anything changed?', 'How much changed?', 'What changed?'],
  },
  optical_sar: {
    tab: 'Optical + radar',
    images: 'One optical and one radar image of the same area.',
    request: 'Ask about water or vegetation, and whether the two sensors agree.',
    placeholder: 'E.g. Is there water?',
    waiting: 'Measuring both images; this usually takes a few seconds.',
    examples: ['Is there water?', 'How much vegetation is there?', 'Compare the two sensors'],
  },
} as const

function message(err: unknown): string {
  return err instanceof ApiError ? err.message : 'Something went wrong while talking to the backend.'
}

function isAbort(err: unknown): boolean {
  return err instanceof DOMException && err.name === 'AbortError'
}

export default function App() {
  const [mode, setMode] = useState<Mode>('single')
  const [pairFiles, setPairFiles] = useState<PairFiles>(NO_PAIR)
  const [pairBenchmark, setPairBenchmark] = useState(false)
  const [pairModalities, setPairModalities] = useState<PairModalities>(NO_MODALITIES)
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
  const runValidation = (nextFile: File | null, nextOptions: ImageOptions) =>
    startValidation(nextFile ? (signal) => validateImage(nextFile, nextOptions, signal) : null)

  // Two images: checked together (overlap, dates...) once both are chosen.
  const runPairValidation = (
    files: PairFiles,
    benchmarkMode: boolean,
    modalities: PairModalities,
  ) => {
    const [a, b] = files
    startValidation(
      a && b && mode !== 'single'
        ? (signal) => validatePair(mode, [a, b], { benchmarkMode, modalities }, signal)
        : null,
    )
  }

  const startValidation = (
    call: ((signal: AbortSignal) => Promise<ValidationResponse>) | null,
  ) => {
    validateAbort.current?.abort()
    setValidation(null)
    setValidationError(null)
    setResult(null)
    setAnalyzeError(null)
    if (!call) {
      setValidating(false)
      return
    }
    const controller = new AbortController()
    validateAbort.current = controller
    setValidating(true)
    // Results of a superseded request (newer file/option, or reset) are ignored.
    const current = () => validateAbort.current === controller
    call(controller.signal)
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

  const choosePairFile = (index: 0 | 1, next: File | null) => {
    const files: PairFiles = index === 0 ? [next, pairFiles[1]] : [pairFiles[0], next]
    // A sensor set by hand belonged to the old file.
    const modalities: PairModalities =
      index === 0 ? [null, pairModalities[1]] : [pairModalities[0], null]
    setPairFiles(files)
    setPairModalities(modalities)
    runPairValidation(files, pairBenchmark, modalities)
  }

  const changePairBenchmark = (on: boolean) => {
    setPairBenchmark(on)
    runPairValidation(pairFiles, on, pairModalities)
  }

  const changePairModality = (index: 0 | 1, modality: Modality) => {
    const modalities: PairModalities =
      index === 0 ? [modality, pairModalities[1]] : [pairModalities[0], modality]
    setPairModalities(modalities)
    runPairValidation(pairFiles, pairBenchmark, modalities)
  }

  const pair = mode !== 'single'
  const text = MODE_TEXT[mode]
  const haveInput = pair ? pairFiles[0] !== null && pairFiles[1] !== null : file !== null
  const needsQuestion = pair || task !== 'caption'
  const canSubmit =
    haveInput &&
    validation?.valid === true &&
    !validating &&
    !analyzing &&
    (!needsQuestion || query.trim().length > 0)

  const submit = async () => {
    if (!canSubmit) return
    const controller = new AbortController()
    analyzeAbort.current = controller
    setAnalyzing(true)
    setElapsed(0)
    setResult(null)
    setAnalyzeError(null)
    try {
      const [a, b] = pairFiles
      const reply =
        pair && a && b
          ? await analyzePair(
              [a, b],
              query,
              { benchmarkMode: pairBenchmark, modalities: pairModalities },
              controller.signal,
            )
          : await analyzeImage(file as File, query, task, options, controller.signal)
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
    setPairFiles(NO_PAIR)
    setPairBenchmark(false)
    setPairModalities(NO_MODALITIES)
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

  // Switching the mode starts over.
  const switchMode = (next: Mode) => {
    if (next === mode) return
    reset()
    setMode(next)
  }

  // Previews of the earlier and later image, in the order the change detector used
  // (it sorts by acquisition date when both dates are known).
  const previews = (() => {
    const imgs = validation?.images ?? []
    let before = imgs[0]?.preview_png_base64 ?? null
    let after = imgs[1]?.preview_png_base64 ?? null
    const ev = result?.evidence
    if (
      ev?.order_from === 'dates' &&
      imgs[1]?.info?.acquired === ev.before &&
      imgs[0]?.info?.acquired !== ev.before
    ) {
      ;[before, after] = [after, before]
    }
    const radar = imgs.findIndex((img) => img.info?.modality === 'sar')
    const preview = (i: number) => imgs[i]?.preview_png_base64 ?? null
    return {
      before,
      after,
      optical: radar < 0 ? null : preview(1 - radar),
      radar: radar < 0 ? null : preview(radar),
    }
  })()

  return (
    <main className="mx-auto flex min-h-svh max-w-6xl flex-col gap-6 p-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold">SatQuery AI</h1>
          <p className="text-sm text-muted-foreground">
            Ask about a satellite image, compare two dates, or combine optical and radar.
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
            <CardTitle>1. {pair ? 'Images' : 'Image'}</CardTitle>
            <CardDescription>{text.images}</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-4">
            <div role="tablist" aria-label="Analysis mode" className="flex flex-wrap gap-1 self-start rounded-md bg-muted p-1">
              {(Object.keys(MODE_TEXT) as Mode[]).map((value) => (
                <button
                  key={value}
                  type="button"
                  role="tab"
                  aria-selected={mode === value}
                  disabled={analyzing}
                  onClick={() => switchMode(value)}
                  className={`rounded px-3 py-1 text-sm ${
                    mode === value ? 'bg-background font-medium shadow-sm' : 'text-muted-foreground'
                  }`}
                >
                  {MODE_TEXT[value].tab}
                </button>
              ))}
            </div>
            {mode !== 'single' ? (
              <PairPanel
                key={`${mode}-${panelKey}`}
                mode={mode}
                files={pairFiles}
                benchmarkMode={pairBenchmark}
                validation={validation}
                validating={validating}
                validationError={validationError}
                disabled={analyzing}
                onFile={choosePairFile}
                onBenchmarkMode={changePairBenchmark}
                onModality={changePairModality}
              />
            ) : (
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
            )}
          </CardContent>
        </Card>

        <div className="flex flex-col gap-6">
          <Card>
            <CardHeader>
              <CardTitle>2. Request</CardTitle>
              <CardDescription>{text.request}</CardDescription>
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
                  placeholder={needsQuestion ? text.placeholder : 'Optional for descriptions'}
                  value={query}
                  maxLength={2000}
                  disabled={analyzing}
                  onChange={(e) => setQuery(e.target.value)}
                  aria-label="Question or request"
                />
                {text.examples.length > 0 && (
                  <div className="flex flex-wrap gap-2" aria-label="Example questions">
                    {text.examples.map((example) => (
                      <Button
                        key={example}
                        type="button"
                        variant="outline"
                        size="sm"
                        disabled={analyzing}
                        onClick={() => setQuery(example)}
                      >
                        {example}
                      </Button>
                    ))}
                  </div>
                )}
                <div className="flex flex-wrap items-center gap-3 text-sm">
                  <label className={`flex items-center gap-2 ${pair ? 'hidden' : ''}`}>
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
                {!haveInput && (
                  <p className="text-xs text-muted-foreground">
                    {pair ? 'Choose both images first.' : 'Choose an image first.'}
                  </p>
                )}
                {haveInput && validation && !validation.valid && (
                  <p className="text-xs text-muted-foreground">
                    Fix the {pair ? 'image pair' : 'image'} problems first.
                  </p>
                )}
                {analyzing && (
                  <p className="text-xs text-muted-foreground">{text.waiting}</p>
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
                {result && <ResultPanel result={result} previews={previews} />}
              </CardContent>
            </Card>
          )}
        </div>
      </div>
    </main>
  )
}
