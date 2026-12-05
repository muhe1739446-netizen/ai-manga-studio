await runBrowser(job, async (page, input, state, observed) => {
  if (input.operation === "submit") return await submit(page, input, state, observed, input.references);
  if (input.operation === "poll") return { ready: ready(state) };
  if (input.operation === "download") {
    return await download(page, input, state, ["original.png", "original.jpg", "original.jpeg", "original.webp"]);
  }
  throw new Stop("error");
});
