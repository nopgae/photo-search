interface Hit { id: string; name: string; score: number; image: string }
interface Answer {
  status: "found" | "maybe" | "not_sure"; message: string; confidence: number; threshold: number;
  results: Hit[]; query_english: string; unknown_words: string[];
}
interface Sample { photo: string; label: string }

function el<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`#${id} 없음`);
  return found as T;
}

const drop = el("drop"), file = el<HTMLInputElement>("file"), preview = el<HTMLImageElement>("preview");
const text = el<HTMLInputElement>("text"), status = el("status"), meter = el("meter"), results = el<HTMLOListElement>("results");
const TITLES = { found: "찾았어요", maybe: "혹시 이 상품인가요?", not_sure: "잘 모르겠어요" };
let running: AbortController | null = null;

function say(state: string, title: string, detail: string): void {
  status.dataset.state = state;
  const strong = document.createElement("strong"), span = document.createElement("span");
  strong.textContent = title;
  span.textContent = detail;
  status.replaceChildren(strong, span);
}

function card(hit: Hit, n: number): HTMLLIElement {
  const li = document.createElement("li"), img = document.createElement("img"), body = document.createElement("div");
  const rank = document.createElement("div"), score = document.createElement("span"), name = document.createElement("p"), id = document.createElement("p");
  img.src = hit.image;
  img.alt = "";
  rank.className = "rank";
  score.className = "score";
  score.textContent = `점수 ${hit.score.toFixed(3)}`;
  rank.append(`${n + 1}위 `, score);
  name.className = "name";
  name.lang = "en";
  name.textContent = hit.name;
  name.title = hit.name;
  id.className = "id";
  id.textContent = `상품 번호 ${hit.id}`;
  body.append(rank, name, id);
  li.append(img, body);
  return li;
}

function show(answer: Answer): void {
  say(answer.status, TITLES[answer.status], answer.message);
  results.dataset.state = answer.status; // 모르겠을 때는 1위를 크게 보여 주지 않는다
  results.replaceChildren(...answer.results.map(card));
  meter.hidden = answer.results.length === 0;
  meter.dataset.state = answer.status;
  // 막대의 가운데가 기준값이다. 기준의 두 배면 꽉 찬다
  el("fill").style.width = `${Math.min(100, Math.max(0, (answer.confidence / answer.threshold) * 50))}%`;
  el("limit").style.left = "50%";
  const words = answer.query_english ? `찾은 말: ${answer.query_english}. ` : "";
  el("meter-text").textContent = `${words}확신 ${answer.confidence.toFixed(3)}, 기준 ${answer.threshold.toFixed(3)}`;
  if (status.getBoundingClientRect().bottom > innerHeight) status.scrollIntoView({ block: "start" });
}

async function ask(path: string, init: RequestInit): Promise<void> {
  running?.abort();
  const mine = (running = new AbortController());
  say("busy", "찾는 중이에요", "잠깐만 기다려 주세요.");
  results.setAttribute("aria-busy", "true");
  try {
    const response = await fetch(path, { ...init, method: "POST", signal: mine.signal });
    const body = await response.json();
    if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "입력을 확인해 주세요.");
    show(body as Answer);
  } catch (error) {
    if (mine.signal.aborted) return;
    results.replaceChildren();
    meter.hidden = true;
    say("error", "찾지 못했어요", error instanceof TypeError ? "서버에 연결할 수 없어요." : (error as Error).message);
  } finally {
    if (running === mine) results.removeAttribute("aria-busy");
  }
}

function askPhoto(photo: Blob): void {
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.src = URL.createObjectURL(photo);
  preview.alt = "고른 사진";
  preview.hidden = false;
  preview.onerror = () => { preview.hidden = true; };
  text.value = "";
  const form = new FormData();
  form.append("file", photo, "photo");
  void ask("/api/search/image", { body: form });
}

file.addEventListener("change", () => {
  const picked = file.files?.[0];
  if (picked) askPhoto(picked);
  file.value = ""; // 같은 사진을 다시 골라도 찾게
});
for (const name of ["dragenter", "dragover"]) drop.addEventListener(name, (e) => { e.preventDefault(); drop.classList.add("over"); });
for (const name of ["dragleave", "drop"]) drop.addEventListener(name, () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  const dropped = e.dataTransfer?.files[0];
  if (dropped) askPhoto(dropped);
});
document.addEventListener("paste", (e) => {
  const pasted = e.clipboardData?.files[0];
  if (pasted) askPhoto(pasted);
});
el("form").addEventListener("submit", (e) => {
  e.preventDefault();
  if (!text.value.trim()) { text.focus(); return; }
  preview.hidden = true;
  void ask("/api/search/text", { headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: text.value }) });
});

const samples = (await (await fetch("/api/samples")).json()) as Sample[];
el("samples").replaceChildren(...samples.map(({ photo, label }) => {
  const button = document.createElement("button"), img = document.createElement("img");
  button.type = "button";
  img.src = photo;
  img.alt = "예시 사진:";
  button.append(img, label);
  button.addEventListener("click", async () => askPhoto(await (await fetch(photo)).blob()));
  return button;
}));
