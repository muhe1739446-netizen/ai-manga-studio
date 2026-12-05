const protocol = "ai-manga-studio/1";
const gates = ["captcha_blocked", "two_factor_blocked", "payment_blocked", "quota_blocked", "needs_login"];

class Stop extends Error {
  constructor(status) {
    super(status);
    this.status = status;
  }
}

async function observe(page, selectors) {
  const result = await page.evaluate((entries) => {
    try {
      return Object.fromEntries(entries.map(([key, selector]) => {
        const nodes = [...document.querySelectorAll(selector)].filter(node =>
          node.getClientRects().length && getComputedStyle(node).visibility === "visible");
        return [key, { count: nodes.length, text: nodes.length === 1 ? nodes[0].textContent.trim() : "" }];
      }));
    } catch {
      return null;
    }
  }, Object.entries(selectors));
  if (result === null) throw new Stop("selector_changed");
  return result;
}

async function checkPage(page, site, observed) {
  const state = await observe(page, site.selectors);
  for (const gate of gates) {
    if (state[gate]?.count) throw new Stop(gate);
  }
  if (new URL(await page.url()).origin !== new URL(site.url).origin || state.account?.count !== 1) {
    throw new Stop("selector_changed");
  }
  if (state.account.text !== site.expected_account) throw new Stop("needs_login");
  observed.loggedIn = true;
  return state;
}

async function openSpace(input) {
  if (input.space_id) {
    const entry = (await listTaskSpaces()).find(space => space.id === input.space_id);
    if (entry?.ownership === "agentDelegatedToUser") return await takeOverTaskSpace(entry.id);
    if (entry?.ownership === "user") return await claimTaskSpace(entry.id);
    if (entry) return await taskSpace(entry.id);
  }
  return await taskSpace(`manga ${input.round_id}`);
}

async function currentPage(task) {
  const page = (await task.pages())[0];
  if (page) return page;
  const tab = (await task.tabs())[0];
  if (!tab) throw new Stop("selector_changed");
  return await task.adopt(tab.page);
}

function route(site, id) {
  return new URL(site.job_path.replace("{id}", encodeURIComponent(id)), site.url).href;
}

async function runBrowser(input, handler) {
  let task;
  const observed = { edited: false, loggedIn: null };
  let reply;
  try {
    task = await openSpace(input);
    const page = await currentPage(task);
    const url = input.provider_job_id ? route(input.site, input.provider_job_id) : input.site.url;
    await page.goto(url);
    const state = await checkPage(page, input.site, observed);
    if (input.provider_job_id && new URL(await page.url()).pathname !== new URL(url).pathname) {
      throw new Stop("selector_changed");
    }
    reply = { status: "ok", ...await handler(page, input, state, observed) };
  } catch (error) {
    const timedOut = /timeout|timed_out|unresponsive/i.test(String(error?.code ?? ""));
    reply = { status: error instanceof Stop ? error.status : timedOut ? "timeout" : "error" };
  }
  if (input.operation === "submit") reply.submission_not_attempted = !observed.edited;
  if (observed.providerJobId) reply.provider_job_id = observed.providerJobId;
  if (input.operation === "probe") reply.logged_in = reply.status === "needs_login" ? false : observed.loggedIn;
  try {
    if (task && reply.status !== "ok") {
      await task.handOff();
      reply.space_id = task.spaceId;
    } else if (task) {
      await task.finish({ keep: [] });
    }
    reply.released = task !== undefined;
  } catch {
    reply.released = false;
  }
  console.log(JSON.stringify({ protocol, ...reply }));
}

function need(state, ...keys) {
  if (keys.some(key => state[key]?.count !== 1)) throw new Stop("selector_changed");
}

async function submit(page, input, state, observed, attachments) {
  const site = input.site;
  const selectors = site.selectors;
  need(state, "prompt", "submit");
  const [prefix, suffix] = new URL(site.job_path.replace("{id}", "PHASE2BID"), site.url).pathname.split("PHASE2BID");
  if (new URL(await page.url()).pathname.startsWith(prefix)) throw new Stop("selector_changed");
  if (attachments.length) {
    const fileInput = await page.evaluate(selector => {
      const inputs = document.querySelectorAll(selector);
      if (inputs.length !== 1 || !inputs[0].matches('input[type="file"]')) return null;
      return { disabled: inputs[0].disabled, multiple: inputs[0].multiple };
    }, selectors.upload);
    if (!fileInput || fileInput.disabled || (!fileInput.multiple && attachments.length > 1)) {
      throw new Stop("selector_changed");
    }
    observed.edited = true;
    const uploaded = await page.setInputFiles(selectors.upload, attachments);
    if (uploaded?.dialog) throw new Stop("error");
    await checkPage(page, site, observed);
  }
  observed.edited = true;
  await page.fill(selectors.prompt, input.prompt);
  need(await checkPage(page, site, observed), "submit");
  const action = await page.click(selectors.submit, { label: "Submit one generation" });
  if (action?.dialog || action?.popups?.length) throw new Stop("error");
  const parts = { prefix, suffix };
  try {
    await page.waitForFunction(({ prefix, suffix }) => {
      const path = location.pathname;
      return path.startsWith(prefix) && path.endsWith(suffix) && path.length > prefix.length + suffix.length;
    }, parts, { timeout: 15000 });
  } catch {
    await checkPage(page, site, observed);
    throw new Stop("timeout");
  }
  const path = new URL(await page.url());
  await checkPage(page, site, observed);
  const id = decodeURIComponent(path.pathname.slice(prefix.length, path.pathname.length - suffix.length));
  if (!/^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$/.test(id)) throw new Stop("selector_changed");
  observed.providerJobId = id;
  return {};
}

function ready(state) {
  if (state.ready?.count === 1 && !state.generating?.count) return true;
  if (!state.ready?.count && state.generating?.count === 1) return false;
  throw new Stop("selector_changed");
}

async function download(page, input, state, allowedNames) {
  if (!ready(state)) throw new Stop("timeout");
  need(state, "download");
  const link = await page.evaluate(selector => {
    const anchors = document.querySelectorAll(selector);
    const anchor = anchors[0];
    if (anchors.length !== 1 || !anchor.matches("a[download][href]")) return null;
    const url = new URL(anchor.href);
    if (url.origin !== location.origin || url.protocol !== "https:" || url.username || url.password) return null;
    return { url: url.href, filename: anchor.download || url.pathname.split("/").at(-1) };
  }, input.site.selectors.download);
  const suffix = link?.filename.match(/\.[a-z0-9]+$/i)?.[0].toLowerCase();
  const name = `original${suffix}`;
  if (!allowedNames.includes(name)) throw new Stop("selector_changed");
  // Save the bytes of the verified official link directly. The SDK's browser
  // download event creates a separate temporary file outside our control.
  const response = await page.fetch(link.url, { saveAs: input.download_paths[name], timeout: 60000 });
  if (!response.ok || response.status !== 200 || response.url !== link.url) throw new Stop("error");
  return { artifact_source: "official_download", download_name: name };
}

async function selectOptions(page, selector) {
  const options = await page.evaluate(selector => {
    const elements = document.querySelectorAll(selector);
    const select = elements[0];
    if (elements.length !== 1 || select.tagName !== "SELECT" || select.disabled || !select.getClientRects().length) {
      return null;
    }
    return [...select.options].filter(option => option.value && !option.disabled && !option.parentElement.disabled)
      .map(option => ({ value: option.value, label: option.label.trim() }));
  }, selector);
  if (!options?.length) throw new Stop("selector_changed");
  return options;
}
