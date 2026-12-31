import { getToken } from "./auth";
import type { RunStatus, StreamEvent } from "./types";

const BASE = "/api";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

/** HTTP 状态 → 用户能看懂的中文提示。 */
function humanize(status: number): string {
  if (status === 401) return "登录已过期,请重新登录";
  if (status === 429) return "请求过于频繁,请稍后再试";
  if (status === 422) return "输入过长或格式不正确";
  if (status >= 500) return "服务暂时不可用,请稍后重试";
  return `请求失败(${status})`;
}

function request(path: string, options: RequestInit = {}) {
  const headers = new Headers(options.headers);
  headers.set("Authorization", `Bearer ${getToken()}`);
  return fetch(`${BASE}${path}`, { ...options, headers });
}

// 断开连接只停止接收事件，服务端会继续执行。用首帧的 run_id 恢复。
export async function streamChat(
  params: { threadId: string; message: string },
  onEvent: (e: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const resp = await request("/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ thread_id: params.threadId, message: params.message }),
    signal,
  });
  await consumeSse(resp, onEvent);
}

/** 重连:补看某次运行的事件(刷新页面后恢复现场)。 */
export async function resumeRun(
  runId: string,
  onEvent: (e: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const resp = await request(`/chat/runs/${runId}/stream`, {
    signal,
  });
  await consumeSse(resp, onEvent);
}

/** 查询一次运行的状态与结果(刷新页面后先查它,已完成就直接显示答案)。 */
export async function getRun(runId: string): Promise<RunStatus> {
  const resp = await request(`/chat/runs/${runId}`, {
    cache: "no-store",
  });
  if (!resp.ok) throw new ApiError(resp.status, humanize(resp.status));
  return (await resp.json()) as RunStatus;
}

// 普通链接无法携带 Authorization，先取回文件再触发下载。
export async function downloadReport(runId: string): Promise<void> {
  const resp = await request(`/chat/runs/${runId}/report.pdf`, {
    cache: "no-store",
  });
  if (!resp.ok) throw new ApiError(resp.status, humanize(resp.status));

  const cd = resp.headers.get("Content-Disposition") ?? "";
  const name = /filename="([^"]+)"/.exec(cd)?.[1] ?? `ruixue-report-${runId.slice(0, 8)}.pdf`;

  const url = URL.createObjectURL(await resp.blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  // 必须撤销,否则这份 blob 会一直占着内存直到刷新页面
  URL.revokeObjectURL(url);
}

export interface DatasetSummary {
  dataset_id: string;
  filename: string;
  n_rows: number;
  features: string[];
  targets: string[];
  unrecognized_columns: string[];
}

export interface KbDoc {
  doc_id: string;
  filename: string;
  n_chunks: number;
  created_at: string;
}

async function upload<T>(path: string, file: File): Promise<T> {
  const form = new FormData();
  form.append("file", file);
  // 让浏览器生成带 boundary 的 Content-Type。
  const resp = await request(path, { method: "POST", body: form });
  if (!resp.ok) {
    const body = await resp.json().catch(() => null);
    const detail = body?.detail;
    const message = typeof detail === "string" && detail ? detail : humanize(resp.status);
    throw new ApiError(resp.status, message);
  }
  return resp.json();
}

export function uploadDataset(file: File) {
  return upload<DatasetSummary>("/datasets", file);
}

export function uploadKbDoc(file: File) {
  return upload<Omit<KbDoc, "created_at">>("/kb/docs", file);
}

/** 列出我的知识库资料。 */
export async function listKbDocs(): Promise<KbDoc[]> {
  const resp = await request("/kb/docs");
  if (!resp.ok) throw new ApiError(resp.status, humanize(resp.status));
  return ((await resp.json()) as { docs: KbDoc[] }).docs;
}

/** 删除一份资料(含全部切块与向量)。 */
export async function deleteKbDoc(docId: string): Promise<void> {
  const resp = await request(`/kb/docs/${docId}`, {
    method: "DELETE",
  });
  if (!resp.ok) throw new ApiError(resp.status, humanize(resp.status));
}

/** 读一条 SSE 响应,逐事件回调。streamChat 与 resumeRun 共用。 */
async function consumeSse(resp: Response, onEvent: (e: StreamEvent) => void): Promise<void> {
  if (!resp.ok || !resp.body) {
    throw new ApiError(resp.status, humanize(resp.status));
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const emit = (chunk: string) => {
    const data = chunk
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n")
      .trim();
    if (!data) return;
    let event: StreamEvent;
    try {
      event = JSON.parse(data) as StreamEvent;
    } catch {
      return; // 忽略格式异常的单帧，继续读取后续事件。
    }
    onEvent(event);
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // SSE 以空行分隔事件;最后一段可能不完整,留在 buffer 里等下一批
    const chunks = buffer.split(/\r?\n\r?\n/);
    buffer = chunks.pop() ?? "";
    chunks.forEach(emit);
  }

  buffer += decoder.decode();
  if (buffer.trim()) emit(buffer);
}

/** 健康检查:用于顶栏显示后端是否在线。 */
export async function checkHealth(): Promise<boolean> {
  try {
    const r = await fetch(`${BASE}/health`, { cache: "no-store" });
    return r.ok;
  } catch {
    return false;
  }
}
