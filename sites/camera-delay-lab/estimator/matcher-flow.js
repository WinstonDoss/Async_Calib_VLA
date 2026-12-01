const candidate = document.getElementById('candidate');
const replayFrameAge = 20;
const currentStep = 48;
function inspectCandidate() {
  const age = Number(candidate.value);
  const percent = experiment.matcher.prob[replayFrameAge][age] * 100;
  const probability = percent < 0.01 ? 'less than 0.01%' : percent.toFixed(1) + '%';
  document.getElementById('candidateLabel').textContent = age + ' steps';
  document.getElementById('candidateResult').textContent =
    'Step ' + (currentStep - age) + ' · ' + probability + ' probability';
  candidate.setAttribute('aria-valuetext', age + ' steps old');
}
candidate.addEventListener('input', inspectCandidate);
inspectCandidate();
