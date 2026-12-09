import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';

type Citation = { filename: string; page: number; excerpt: string };
type Message = { role: 'user' | 'assistant'; content: string; citations?: Citation[] };
type FileStatus = { filename: string; status: string; pages?: number; message?: string };
type UploadResult = { session_id: string; files: FileStatus[]; indexed_pages: number };

const API = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '');
const prompts = ['What are the key findings?', 'Which pages mention deadlines?', 'What information is missing?'];

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API + path, init);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = body?.detail;
    const rejected = detail?.files?.filter((file: FileStatus) => file.status === 'rejected').map((file: FileStatus) => file.message || file.filename);
    throw new Error(typeof detail === 'string' ? detail : detail?.message || (rejected?.length ? rejected.join(' ') : 'Request failed (' + response.status + ').'));
  }
  return response.status === 204 ? undefined as T : response.json();
}

export default function App() {
  const [sessionId, setSessionId] = useState('');
  const [documents, setDocuments] = useState<FileStatus[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState('');
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState('');
  const [mode, setMode] = useState('Local evidence search');
  const fileInput = useRef<HTMLInputElement>(null);
  const chatEnd = useRef<HTMLDivElement>(null);

  useEffect(() => chatEnd.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }), [messages, busy]);
  useEffect(() => {
    void request<{ generation_mode: string }>('/health/ready')
      .then((health) => setMode(health.generation_mode === 'gemini' ? 'Gemini free tier' : 'Local evidence search'))
      .catch(() => undefined);
  }, []);

  async function upload(files: FileList | null) {
    if (!files?.length) return;
    setError('');
    setUploading(true);
    const data = new FormData();
    Array.from(files).forEach((file) => data.append('files', file));
    try {
      const result = await request<UploadResult>('/api/sessions', { method: 'POST', body: data });
      setSessionId(result.session_id);
      setDocuments(result.files);
      setMessages([]);
      if (fileInput.current) fileInput.current.value = '';
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not index these files.');
    } finally {
      setUploading(false);
    }
  }

  async function ask(event?: FormEvent, suggested?: string) {
    event?.preventDefault();
    const prompt = (suggested ?? question).trim();
    if (!prompt || !sessionId || busy) return;
    setError('');
    setQuestion('');
    setMessages((old) => [...old, { role: 'user', content: prompt }]);
    setBusy(true);
    try {
      const result = await request<{ answer: string; citations: Citation[]; model: string }>(
        '/api/sessions/' + sessionId + '/chat',
        { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: prompt }) },
      );
      setMode(result.model === 'local-evidence' ? 'Local evidence search' : 'Gemini free tier');
      setMessages((old) => [...old, { role: 'assistant', content: result.answer, citations: result.citations }]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The answer service could not complete the request.');
      setMessages((old) => old.slice(0, -1));
      setQuestion(prompt);
    } finally {
      setBusy(false);
    }
  }

  async function reset() {
    if (sessionId) await request<void>('/api/sessions/' + sessionId, { method: 'DELETE' }).catch(() => undefined);
    setSessionId('');
    setDocuments([]);
    setMessages([]);
    setQuestion('');
    setError('');
    setMode('Local evidence search');
    if (fileInput.current) fileInput.current.value = '';
  }

  function exportChat() {
    const text = messages.map((item) => item.role.toUpperCase() + '\n' + item.content + (item.citations?.length ? '\nSources: ' + item.citations.map((c) => c.filename + ', p. ' + c.page).join('; ') : '')).join('\n\n');
    const url = URL.createObjectURL(new Blob([text], { type: 'text/plain' }));
    const link = document.createElement('a');
    link.href = url; link.download = 'pdf-chat-transcript.txt'; link.click(); URL.revokeObjectURL(url);
  }

  return <div className="app-shell">
    <header className="topbar">
      <a className="brand" href="#top" aria-label="Folio PDF reader"><span className="brand-mark">F</span><span>Folio<span className="brand-dot">.</span></span></a>
      <div className="top-actions"><span className="privacy-pill"><span className="status-dot" /> Session-only workspace</span>{messages.length > 0 && <button className="quiet-button" onClick={exportChat}>Export chat</button>}<button className="quiet-button" onClick={reset}>Reset session</button></div>
    </header>
    <main id="top" className="workspace">
      <aside className="sidebar" aria-label="Document workspace">
        <div className="side-heading"><div><span className="eyebrow">THE READING DESK</span><h2>Documents</h2></div><span className="count">{documents.filter((item) => item.status === 'indexed').length}</span></div>
        <label className={'dropzone ' + (uploading ? 'is-loading' : '')} htmlFor="pdf-files" onDragOver={(event) => event.preventDefault()} onDrop={(event) => { event.preventDefault(); void upload(event.dataTransfer.files); }}>
          <span className="upload-icon" aria-hidden="true">↑</span><strong>{uploading ? 'Indexing PDFs…' : 'Add your PDFs'}</strong>
          <span>Drop files here or <u>browse</u></span><small>PDF · 20 MB per file · 50 MB total</small>
          <input ref={fileInput} id="pdf-files" type="file" accept="application/pdf,.pdf" multiple onChange={(event) => void upload(event.target.files)} disabled={uploading} />
        </label>
        <div className="file-list" aria-live="polite">{documents.map((file, index) => <div className="file-row" key={file.filename + index}>
          <span className="pdf-icon">PDF</span><span className="file-meta"><strong title={file.filename}>{file.filename}</strong><small>{file.status === 'indexed' ? file.pages + ' pages indexed' : file.message || file.status}</small></span><span className={file.status === 'indexed' ? 'file-state ready' : 'file-state failed'} aria-label={file.status}>{file.status === 'indexed' ? '✓' : '!'}</span>
        </div>)}{!documents.length && <p className="empty-files">Your files will appear here after upload.</p>}</div>
        <div className="sidebar-foot"><span className="shield" aria-hidden="true">↳</span><p>Files stay in session memory for up to two hours. {mode === 'Local evidence search' ? 'Search runs locally on this API.' : 'Relevant excerpts are sent to Google Gemini. Use synthetic or non-sensitive PDFs with free-tier credentials.'}</p></div>
      </aside>
      <section className="chat-panel" aria-label="PDF chat">
        <div className="chat-header"><div><span className="eyebrow">READING ROOM / EVIDENCE SEARCH</span><h1>Ask the documents</h1><p>Every answer stays close to the page it came from.</p></div><span className="model-chip"><span className="status-dot" />{mode}</span></div>
        <div className={'conversation ' + (messages.length ? 'has-messages' : '')} aria-live="polite">
          {!sessionId && !uploading && <div className="welcome-card"><div className="welcome-symbol" aria-hidden="true">F</div><span className="eyebrow">A READING ROOM FOR YOUR FILES</span><h2>Find the passage.<br /><em>Keep the context.</em></h2><p>Bring several PDFs into one quiet workspace. Ask a question, then open the cited page excerpt and judge the evidence for yourself.</p><div className="welcome-steps"><span><b>01</b> Add PDFs</span><span><b>02</b> Ask a question</span><span><b>03</b> Read the source</span></div></div>}
          {uploading && <div className="loading-card"><span className="spinner" /><div><strong>Preparing your documents</strong><p>Checking each PDF and building the session search index.</p></div></div>}
          {sessionId && !messages.length && !uploading && <div className="starter"><span className="eyebrow">START WITH A QUESTION</span><h2>What would you like to find?</h2><p>Answers use only the uploaded pages. If the documents don't support an answer, you'll be told.</p><div className="suggestions">{prompts.map((item) => <button key={item} onClick={() => void ask(undefined, item)}>{item}<span aria-hidden="true">↗</span></button>)}</div></div>}
          {messages.map((message, index) => <article className={'message ' + message.role} key={index}><div className="avatar" aria-hidden="true">{message.role === 'assistant' ? 'F' : 'YOU'}</div><div className="message-body"><span className="message-label">{message.role === 'assistant' ? 'FOLIO / RESPONSE' : 'YOUR QUESTION'}</span><p>{message.content}</p>
            {message.citations?.map((citation, citationIndex) => <details className="citation" id={'source-' + index + '-' + citationIndex} key={citation.filename + citation.page + citationIndex}><summary><span className="citation-symbol">↗</span>{citation.filename}<span className="page-tag">Page {citation.page}</span></summary><blockquote>{citation.excerpt}</blockquote></details>)}
          </div></article>)}
          {busy && <div className="message assistant"><div className="avatar">F</div><div className="message-body"><span className="message-label">FOLIO / RESPONSE</span><p className="thinking"><span /> Searching the indexed pages…</p></div></div>}
          <div ref={chatEnd} />
        </div>
        {error && <div className="error-banner" role="alert"><span>!</span><p>{error}</p><button onClick={() => setError('')} aria-label="Dismiss error">×</button></div>}
        <form className="composer" onSubmit={(event) => void ask(event)}>
          <label className="sr-only" htmlFor="question">Ask a question about your PDFs</label>
          <textarea id="question" value={question} onChange={(event) => setQuestion(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); void ask(); } }} placeholder={sessionId ? 'Ask a follow-up about your PDFs…' : 'Upload PDFs to start asking questions…'} disabled={!sessionId || busy} rows={1} />
          <button className="send-button" type="submit" disabled={!sessionId || !question.trim() || busy} aria-label="Send question">↑</button>
          <div className="composer-note"><span>Enter to send <i>·</i> Shift + Enter for a new line</span><span>Evidence first, always.</span></div>
        </form>
      </section>
    </main>
    <footer className="page-footer"><span>Folio <span className="brand-dot">·</span> PDF reading room</span><span>Check important details against the original page.</span></footer>
  </div>;
}
