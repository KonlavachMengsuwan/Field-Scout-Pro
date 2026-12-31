/* Interactive examples from actual v1.0 browser output. */
(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const views = [
    ["plants","Plant detection","Plant boxes","Each box marks a plant proposal. Look for the small weed boxes between the rows. A box can include bare soil."],
    ["leaves","Leaf detection","Leaf boxes","These boxes locate beet leaves. Leaves on the same parent share a color. Leaf boxes can overlap, even when the visible surfaces do not."],
    ["sem","Semantic","Class coverage","Each pixel has a class. This frame has 7.56% predicted crop cover and 0.17% predicted weed cover. Dark soil and missed plants remain uncolored."],
    ["pan","Panoptic","Individual plants","A class tells you what grows here. An instance ID separates one plant from the next, even when they share the same class."],
    ["leaf","Leaf instances","Individual leaves","Each colored region traces a predicted beet leaf. A folded leaf or two touching leaves can change the count."],
    ["hier","Linked leaves","Linked leaves","The multicolored leaves belong to one selected sugar beet. The app linked 49 leaves across the photo. The greens on other plants show plant masks."],
    ["agn","Class-agnostic","Links without classes","This view uses overlap to associate leaves with any parent plant. The field leaf model learned from beet leaves. Links on other species are experimental."],
    ["amaranth-leaves","Weed close-up","Red-root amaranth","The close-up classifier ranked Amaranthus retroflexus first among 12 weed species. A separate model outlined 12 leaves at the default 48% threshold."]
  ];
  const photoPath = id => reviewData.pictures?.[id] || "figures/"+id+".jpg";
  function show(i) {
    const [key,,title,legend] = views[i], weed = i === 7;
    const raw = weed ? "amaranth" : "field";
    el("before").src = photoPath(raw);
    el("before").alt = weed ? "Original red-root amaranth close-up" : "Original PhenoBench sugar beet row";
    el("after").src = photoPath(key);
    el("after").alt = title+" predicted by Field Scout Pro";
    el("source").textContent = weed ? "01  /  Single weed" : "01  /  Sugar beet row";
    el("viewTitle").textContent = title;
    el("caption").textContent = (weed ? "CropAndWeedAndLeaf" : "PhenoBench")+" · Saved v1.0 output. Drag the divider or use the arrow keys.";
    el("legend").textContent = legend;
    el("stats").innerHTML = (weed ? [["12","Leaf masks"],["99.6%","Top score"],["12","Species options"]] :
      [["9","Crops"],["5","Weeds"],["49","Beet leaves"]]).map(([n,t])=>"<div><strong>"+n+"</strong><small>"+t+"</small></div>").join("");
    el("reference").textContent = weed ? "The score ranks names. Even a high score can be wrong, especially for a species outside the training list." :
      "Reference labels include 8 beets, 7 weeds and 57 leaves in this photo. Compare these with the predictions above. Count differences alone cannot tell you which detections matched.";
    [...el("tabs").children].forEach((btn,j)=>btn.setAttribute("aria-pressed",i===j));
  }
  views.forEach(([,label],i)=>{
    const button = document.createElement("button");
    button.innerHTML = "<small>0"+(i+1)+"</small> "+label;
    button.addEventListener("click",()=>show(i));
    el("tabs").append(button);
  });
  el("split").oninput = () => {
    const pos = el("split").value+"%";
    el("after").style.clipPath = "inset(0 0 0 "+pos+")";
    el("seam").style.left = pos;
  };
  show(5);
  const rows = reviewData.records;
  for (const r of rows) {
    const suffix = r.potato_ref ? " · potatoes" : r.tiny_ref ? " · tiny weeds" : "";
    el("photo").add(new Option("Photo "+String(r.photo).padStart(3,"0")+suffix,r.photo));
  }
  function inspect(index) {
    index = (index+rows.length)%rows.length;
    el("photo").selectedIndex = index;
    const r = rows[index];
    const pair = (key,title) => "<tr><td>"+title+"</td><td>"+r["multi_"+key]+"</td><td>"+r["detail_"+key]+"</td></tr>";
    const section = r.main ? "Main test" : "Potato extension";
    const text = ["<p class='note' style='margin-top:12px'>"+section+" · Session "+r.session+"</p>",
      "<table><thead><tr><th>Observation</th><th>Multi-Crop</th><th>Detail</th></tr></thead><tbody>"];
    if (r.potato_ref || !r.main) {
      text.push(pair("potato_pred","Potato suggestions"),pair("potato_named","Correctly named"),pair("potato_hit","Located as crop"));
    }
    if (r.main) text.push(pair("weed_pred","Weed boxes"),pair("weed_hit","Matched weeds"),pair("tiny_hit","Tiny labels found"),pair("crop_pred","Crop boxes"));
    text.push("</tbody></table><p><strong>Labels</strong> &nbsp; "+((r.potato_ref || !r.main) ? r.potato_ref+" potato plants. " : "")+
      (r.main ? r.crop_ref+" crops and "+r.weed_ref+" weeds, including "+r.tiny_ref+" tiny weeds." : "")+"</p>");
    if(r.photo === 197) text.push("<p class='note' style='margin-top:10px'>Seven suggestions look closer to eight plants, but only four matched in either version. Three extra suggestions made the total look better.</p>");
    if(r.photo === 88) text.push("<p class='note' style='margin-top:10px'>This is one of two photos with overlapping potato boxes. Here the additional potato suggestion matched a labeled plant.</p>");
    el("case").innerHTML = text.join("");
  }
  el("photo").onchange = () => inspect(el("photo").selectedIndex);
  el("prev").onclick = () => inspect(el("photo").selectedIndex-1);
  el("next").onclick = () => inspect(el("photo").selectedIndex+1);
  inspect(rows.findIndex(r=>r.photo===197));
  let localURL, verifiedKit, activeVersion;
  const report = s => el("status").textContent=s;
  el("pick").onclick = () => el("kit").click();
  el("pick11").onclick = () => el("detector11").click();
  el("kit").onchange = () => assemble(el("kit"));
  el("detector11").onchange = () => assemble(el("detector11"));
  async function assemble(input) {
    const file = input.files[0];
    if (!file) return;
    const upgrade = input === el("detector11");
    const kit = upgrade ? verifiedKit : file;
    el("pick").disabled = el("pick11").disabled = true;
    el("open").hidden = el("save").hidden = true;
    try {
      const result = await buildFromKit(kit,reviewData.bundle,report,upgrade ? file : null);
      const next = URL.createObjectURL(result);
      if(localURL) URL.revokeObjectURL(localURL);
      localURL = next;
      verifiedKit = kit;
      activeVersion = upgrade ? "v1.1" : "v1.0";
      el("pick11").hidden = upgrade;
      el("open").textContent = "Open Field Scout Pro " + activeVersion + " ↗";
      el("save").download = "Field-Scout-Pro-" + activeVersion + ".html";
      for (const id of ["open","save"]) el(id).href = localURL;
      report(upgrade ?
        "Verified v1.1. Open photos with Detail scan on to try Standard, Fewer alerts and Wider search. Keep the saved app private." :
        "Verified v1.0. Open it now or choose Add v1.1 detector and select Training/trained/B.onnx from v1.1. Keep the saved app private.");
    } catch (e) {
      report((e.message || "Unable to open this file.") +
        (localURL ? " Your verified " + activeVersion + " remains available." : ""));
    } finally {
      el("open").hidden = el("save").hidden = !localURL;
      el("pick").disabled = el("pick11").disabled = false;
      input.value = "";
    }
  }
})();
