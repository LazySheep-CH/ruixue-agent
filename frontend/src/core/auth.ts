const TOKEN_KEY = "ruixue_token";
const NAME_KEY = "ruixue_username";
const BASE = "/api";

export interface AuthResult {
  access_token: string;
  username: string;
}

export function getToken(): string {
  if (typeof window === "undefined") return "";
  return localStorage.getItem(TOKEN_KEY) ?? "";
}

export function getUsername(): string {
  if (typeof window === "undefined") return "";
  return localStorage.getItem(NAME_KEY) ?? "";
}

export function saveAuth(r: AuthResult): void {
  localStorage.setItem(TOKEN_KEY, r.access_token);
  localStorage.setItem(NAME_KEY, r.username);
}

export function clearAuth(): void {
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(NAME_KEY);
}

/** 注册或登录。失败时抛出后端给的中文提示。 */
export async function submitCredentials(
  mode: "login" | "register",
  username: string,
  password: string,
): Promise<AuthResult> {
  const resp = await fetch(`${BASE}/auth/${mode}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });

  if (!resp.ok) {
    let detail = mode === "login" ? "登录失败" : "注册失败";
    try {
      const body = await resp.json();
      // FastAPI 校验错误(422)的 detail 是数组,取第一条的 msg
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail) && body.detail[0]?.msg) {
        detail = "用户名至少 3 位,密码至少 6 位";
      }
    } catch {
      /* 保底用默认提示 */
    }
    throw new Error(detail);
  }

  const data = (await resp.json()) as AuthResult;
  saveAuth(data);
  return data;
}

// 网络异常时保留本地登录态。
export type TokenStatus = "valid" | "invalid" | "unreachable";

export async function verifyToken(): Promise<TokenStatus> {
  const token = getToken();
  if (!token) return "invalid";
  try {
    const r = await fetch(`${BASE}/auth/me`, {
      headers: { Authorization: `Bearer ${token}` },
      cache: "no-store",
    });
    if (r.ok) return "valid";
    if (r.status === 401 || r.status === 403) return "invalid";
    return "unreachable";
  } catch {
    return "unreachable";
  }
}
