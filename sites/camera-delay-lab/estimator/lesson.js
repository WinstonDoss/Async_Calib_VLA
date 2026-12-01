const slider = document.querySelector('#age');
const field = id => document.getElementById(id);
function updateReplay() {
  const age = Number(slider.value);
  const guess = experiment.matcher.est[age];
  const frame = 48 - age;
  field('received').src = 'assets/frame-' + age + '.png';
  field('received').alt = 'Recorded gripper view at step ' + frame;
  field('then').textContent = 't = ' + frame;
  field('milliseconds').textContent = age * 12.5 + ' ms';
  slider.setAttribute('aria-valuetext', age + ' steps, ' + age * 12.5 + ' milliseconds');
  field('flow').textContent = 'The matcher estimates ' + guess + ' steps. Retrieve state ' + (48 - guess) + ' and execute commands ' + guess + '–' + (guess + 15) + ' (counting from zero).';
  const probabilities = experiment.matcher.prob[age];
  field('bars').replaceChildren(...probabilities.map((p, i) => {
    const bar = document.createElement('i');
    bar.style.height = Math.max(.6, p * 100) + '%';
    bar.classList.toggle('best', i === guess);
    bar.title = i + ' steps · ' + (100*p).toFixed(1) + '%';
    return bar;
  }));
  const message = 'True age ' + age + ' · Matcher ' + guess + ' (' + (100*probabilities[guess]).toFixed(1) + '%) · Baseline ' + experiment.position.est[age] + ' steps';
  field('prediction').textContent = message;
  field('bars').setAttribute('aria-label', message);
}
slider.addEventListener('input', updateReplay);
updateReplay();

function drawValidationCurve() {
  const ns = 'http://www.w3.org/2000/svg';
  function element(name, attrs, content) {
    const el = document.createElementNS(ns, name);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    if (content !== undefined) el.textContent = content;
    return el;
  }
  const svg = element('svg', {viewBox:'0 0 460 190',role:'img','aria-label':'Validation error in steps over 30 epochs. The matcher reached its minimum at epoch 24 and the position baseline at epoch 30.'});
  const x = epoch => 35+(epoch-1)*411/29;
  const y = mae => 153-130*mae/1.8;
  for (const val of [0, .5, 1, 1.5]) {
    svg.append(element('line',{x1:35,x2:446,y1:y(val),y2:y(val),stroke:'#becdbe'}), element('text',{x:27,y:y(val)+4,'text-anchor':'end','font-size':13,fill:'#45594e'},val));
  }
  for (const epoch of [1,10,20,30]) svg.append(element('text',{x:x(epoch),y:173,'text-anchor':'middle','font-size':13,fill:'#45594e'},epoch));
  svg.append(element('text',{x:235,y:188,'text-anchor':'middle','font-size':12,fill:'#45594e'},'Training epoch'));
  for (const [name,color] of [['position','#9c4628'],['matcher','#19584c']]) {
    const rows=experiment[name].training;
    svg.append(element('polyline',{points:rows.map(row=>x(row.epoch)+','+y(row.validation_mae)).join(' '),fill:'none',stroke:color,'stroke-width':2.5}));
    const best=rows[experiment[name].epoch-1];
    svg.append(element('circle',{cx:x(best.epoch),cy:y(best.validation_mae),r:4.5,fill:color}));
  }
  field('curve').append(svg);
}
drawValidationCurve();

field('load-example').addEventListener('click', () => {
  slider.value = '20';
  updateReplay();
  slider.focus({preventScroll: true});
  field('received').scrollIntoView({block: 'center'});
});

const confidence = field('correct-prob');
function updateLoss() {
  const percent = Number(confidence.value);
  const agePenalty = -Math.log(percent / 100);
  const positionContribution = 0.1 * 0.50;
  field('percent').textContent = percent + '%';
  confidence.setAttribute('aria-valuetext', percent + ' percent');
  field('loss-readout').textContent = 'Age penalty ' + agePenalty.toFixed(2)
    + ' + position contribution ' + positionContribution.toFixed(2)
    + ' = total loss ' + (agePenalty + positionContribution).toFixed(2) + '.';
}
confidence.addEventListener('input', updateLoss);
updateLoss();
