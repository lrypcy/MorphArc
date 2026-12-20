// Each rank carries its own graph, measurements and comparison domain.
const summary = globalGraph.parity;
const ranks = globalGraph.ranks || [];
function switchRank(index, key, target) {
  data = index < 0 ? globalGraph : ranks[index];
  $("rank").value = index;
  nodes = data.nodes;
  byName = new Map(nodes.map(n => [n.name,n]));
  layers = [...new Set(nodes.map(n => n.layer).filter(i => i!=null))];
  stats = new Map(data.before.map(n => [n.name,n]));
  $("layer").replaceChildren(new Option("Input / output","null"));
  for (const i of layers) $("layer").add(new Option("Layer "+i,i));
  $("results").hidden = true;
  $("search").value = "";
  const selected = byName.get(key) || byName.get(report().first_difference) || nodes[0];
  choose(selected, target);
}
function addTable(columns) {
  const table = el("table");
  const header = table.createTHead().insertRow();
  for (const name of columns) header.append(el("th",name));
  root.append(table);
  return table.createTBody();
}
function communication() {
  $("title").textContent = "Communication by rank";
  $("subtitle").textContent = "Prefill in execution order · Select an event to inspect its rank graph";
  $("notice").textContent = "Bars show local synchronized duration. Bytes count the logical contribution per rank. Clocks are independent.";
  const events = ranks.flatMap(r => r.events);
  if (!events.length) {
    root.append(el("p","This deployment has no inter-rank transfers.","empty"));
    return;
  }
  const maxTime = Math.max(1,...events.map(e => e.us));
  const body = addTable(["Operation", ...ranks.map(r => "Rank "+r.rank+" · stage "+r.stage+" / lane "+r.lane)]);
  body.closest("table").className="events";
  const groups = new Map();
  for (const r of ranks) {
    for (const e of r.events) {
      const key = e.op==="send" ? r.rank+" → "+e.attrs.peer :
                  e.op==="recv" ? e.attrs.peer+" → "+r.rank : e.name;
      if (!groups.has(key)) groups.set(key, new Map());
      groups.get(key).set(r.rank,e);
    }
  }
  for (const [key,group] of groups) {
    const row = body.insertRow();
    row.insertCell().textContent = key;
    for (const r of ranks) {
      const cell = row.insertCell(), e = group.get(r.rank);
      if (!e) { cell.textContent="—"; continue; }
      const label = ({reduce:"All-reduce",gather:"All-gather",gather_tail:"Gather tail",send:"Send",recv:"Receive"})[e.op];
      const button = btn(label, () => switchRank(r.rank,e.name,1),"transfer");
      const duration = e.us < 1000 ? e.us.toFixed(1)+" µs" : (e.us/1000).toFixed(2)+" ms";
      button.append(el("small", e.attrs.bytes.toLocaleString("en-US")+" B · "+duration));
      const bar = el("span");
      bar.style.width = Math.max(1,100*e.us/maxTime)+"%";
      button.append(bar);
      button.title = "Rank "+r.rank+" · local start "+num(e.start_us/1000)+" ms";
      cell.append(button);
    }
  }
}
function parityTable() {
  $("title").textContent = "Output parity";
  $("subtitle").textContent = summary.framework+" vs "+summary.target+" "+summary.precision+" · TP "+summary.tp+" / PP "+summary.pp;
  $("notice").textContent = "Each cached position uses the same input prefix as the corresponding framework output. Divergence is measured from the reference distribution.";
  let body = addTable(["Execution","Reference ID","Result ID","Top-k overlap","Relative L2","Max abs","Cosine","KL"]);
  for (const d of [summary.output,...summary.positions]) {
    const row = body.insertRow();
    row.insertCell().textContent = d.position==null ? "Full prefill" : "KV cache · "+d.position;
    if (!d.finite) { row.insertCell().textContent="Nonfinite"; continue; }
    for (const v of [d.reference_ids[0],d.actual_ids[0],num(100*d.topk_overlap)+"%",num(d.relative_l2),num(d.max_abs),num(d.cosine),num(d.kl)])
      row.insertCell().textContent=v;
    if (!d.top1 || d.relative_l2>summary.limit) row.className="warn";
  }
  root.append(el("h3","Largest intermediate differences","empty"));
  body=addTable(["Global node","Relative L2","Max abs","Mean abs","Index","Reference","Result"]);
  for (const d of summary.worst) {
    const row=body.insertRow();
    row.insertCell().append(btn(d.name,()=>switchRank(-1,d.name,1)));
    for (const v of [num(d.relative_l2),num(d.max_abs),num(d.mean_abs),d.index?.join(", "),num(d.reference),num(d.actual)])
      row.insertCell().textContent=v;
  }
}
if (summary) {
  $("model").textContent += " · "+summary.precision+" · TP "+summary.tp+" / PP "+summary.pp;
  $("compare").hidden=true;
  $("rank").hidden=!ranks.length;
  $("rank").add(new Option("Full model",-1));
  for (const r of ranks) $("rank").add(new Option("Rank "+r.rank+" · stage "+r.stage+" / lane "+r.lane,r.rank));
  $("rank").onchange=()=>switchRank(Number($("rank").value),selection.name,mode>2?0:mode);
  for (const title of ["Parity","Communication"]) {
    const index=tabs.length;
    const button=btn(title,()=>choose(selection,index,false));
    tabs.push(button);
    document.querySelector(".tabs").append(button);
    if (index===4 && !ranks.length) button.hidden=true;
  }
}
