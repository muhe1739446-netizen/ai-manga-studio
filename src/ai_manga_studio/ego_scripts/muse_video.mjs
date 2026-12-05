function seconds(label) {
  const match = label.match(/^(\d+(?:\.\d+)?)\s*(?:s|seconds?|秒)?$/i);
  return match ? Number(match[1]) : NaN;
}

function dimensions(label) {
  const match = label.match(/^(\d+)\s*[x×]\s*(\d+)$/i);
  if (!match) throw new Stop("selector_changed");
  return match.slice(1).map(Number);
}

await runBrowser(job, async (page, input, state, observed) => {
  const selectors = input.site.selectors;
  if (input.operation === "probe") {
    const durationOptions = await selectOptions(page, selectors.duration);
    const resolutionOptions = await selectOptions(page, selectors.resolution);
    const durations = [...new Set(durationOptions.map(option => seconds(option.label)))];
    const multiReference = await page.evaluate(selector => {
      const controls = document.querySelectorAll(selector);
      const input = controls[0];
      return controls.length === 1 && input.matches('input[type="file"]') && !input.disabled ? input.multiple : null;
    }, selectors.upload);
    if (durations.some(value => !Number.isFinite(value) || value <= 0) || multiReference === null
        || state.native_audio.count > 1) {
      throw new Stop("selector_changed");
    }
    return { durations_seconds: durations, resolutions: resolutionOptions.map(option => dimensions(option.label)),
             multi_reference: multiReference, native_audio: state.native_audio.count === 1 };
  }
  if (input.operation === "submit") {
    const options = await selectOptions(page, selectors.duration);
    const durations = options.map(option => seconds(option.label));
    const fitting = durations.filter(value => value >= input.target_frames / 30);
    const matches = options.filter(option => seconds(option.label) === input.duration_seconds);
    if (durations.some(value => !Number.isFinite(value)) || matches.length !== 1
        || Math.min(...fitting) !== input.duration_seconds) throw new Stop("selector_changed");
    observed.edited = true;
    await page.selectOption(selectors.duration, matches[0].value);
    const current = await checkPage(page, input.site, observed);
    return await submit(page, input, current, observed, [input.first_frame, ...input.references]);
  }
  if (input.operation === "poll") return { ready: ready(state) };
  if (input.operation === "download") return await download(page, input, state, ["original.mp4"]);
  throw new Stop("error");
});
