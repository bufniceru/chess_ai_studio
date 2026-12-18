// The manual uses hypothetical examples. Everything stays in this document.
document.addEventListener("DOMContentLoaded", () => {
  const byId = id => document.getElementById(id);
  const search = byId("puct-lab");
  if (search) {
    const input = byId("cpuct");
    function compare() {
      const c = Number(input.value);
      byId("cpuct-value").textContent = c.toFixed(2);
      const scores = [[0.30, 0.60, 12], [0.12, 0.40, 4]].map(([q, p, visits], i) => {
        const bonus = c * p * Math.sqrt(17) / (1 + visits);
        const bar = search.querySelectorAll(".move-bar")[i];
        const segments = bar.querySelectorAll("i");
        segments[0].style.width = (q / 1.5 * 100) + "%";
        segments[1].style.width = (bonus / 1.5 * 100) + "%";
        bar.querySelector("output").textContent = (q + bonus).toFixed(3);
        return q + bonus;
      });
      byId("choice").textContent = "The next simulation selects " +
        (scores[0] >= scores[1] ? "A." : "B.");
    }
    input.addEventListener("input", compare);
    compare();
  }

  const match = byId("elo-lab");
  if (!match) return;
  const inputs = Array.from(match.querySelectorAll("input"));
  const summary = byId("estimates");
  const track = match.querySelector(".interval-track");
  const band = track.querySelector("i");
  const mark = track.querySelector("b");

  function calculate() {
    const [reference, w, d, l] = inputs.map(el => el.valueAsNumber);
    const games = w + d + l;
    if (inputs.some(el => !Number.isInteger(el.valueAsNumber) || !el.validity.valid)
        || games < 2 || games > 10000 || games % 2 !== 0) {
      summary.textContent = "Use a reference from 0 to 5,000 and nonnegative whole counts totaling 2 to 10,000 games in complete pairs.";
      band.style.width = "0";
      mark.hidden = true;
      return;
    }
    const p = (w + d / 2) / games;
    const pairs = games / 2;
    const radius = Math.sqrt(Math.log(40) / (2 * pairs));
    const low = Math.max(0, p - radius);
    const high = Math.min(1, p + radius);
    const rating = x => Math.round(reference + 400 * Math.log10(x / (1 - x))).toLocaleString("en-US");
    let bounds = "no finite bound";
    if (low > 0 && high < 1) bounds = rating(low) + " to " + rating(high);
    else if (low > 0) bounds = "at least " + rating(low);
    else if (high < 1) bounds = "at most " + rating(high);
    const estimate = p > 0 && p < 1 ? rating(p) : "unavailable";
    mark.hidden = false;
    mark.style.left = "calc(" + (100 * p) + "% - 1.5px)";
    band.style.left = (100 * low) + "%";
    band.style.width = (100 * (high - low)) + "%";
    summary.textContent = pairs + (pairs === 1 ? " pair" : " pairs") +
      " · Score " + (100 * p).toFixed(1) + "% · Estimate " + estimate +
      " · 95% interval " + bounds + ".";
  }
  match.addEventListener("input", calculate);
  match.querySelectorAll("[data-record]").forEach(button => {
    button.addEventListener("click", () => {
      button.dataset.record.split(",").forEach((value, i) => { inputs[i + 1].value = value; });
      calculate();
    });
  });
  calculate();
});
