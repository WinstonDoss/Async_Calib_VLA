(() => {
  const commands = JSON.parse(document.getElementById('first-commands').textContent);
  const picker = document.getElementById('axis-picker');
  const reading = document.getElementById('command-reading');
  const explanations = [
    'On X, all three raw commands exceeded +1. After clipping, each reaches the same upper limit.',
    'On Y, all three commands are positive. Fixed and learned are close together on this axis.',
    reading.textContent,
    'Each gripper command is close to +1. The clearest disagreement in this example is the direction of the vertical move.'
  ];
  picker.hidden = false;
  picker.addEventListener('click', event => {
    const button = event.target.closest('button[data-component]');
    if (!button) return;
    const axis = Number(button.dataset.component);
    for (const control of picker.querySelectorAll('button')) {
      control.setAttribute('aria-pressed', String(control === button));
    }
    for (const row of document.querySelectorAll('.cmd-row')) {
      const value = Math.min(1, Math.max(-1, commands[row.dataset.arm][axis]));
      const bar = row.querySelector('i');
      bar.style.left = (50 + 50 * Math.min(0, value)) + '%';
      bar.style.width = (50 * Math.abs(value)) + '%';
      row.querySelector('b').textContent = (value < 0 ? '−' : '+') + Math.abs(value).toFixed(3);
    }
    reading.textContent = explanations[axis];
  });
})();
