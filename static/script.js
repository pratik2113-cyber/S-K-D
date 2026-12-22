// script.js - small helpers for the Student Skill DNA pages
document.addEventListener("DOMContentLoaded", function () {

  // 1) Tabs (confusion matrices)
  document.querySelectorAll("[data-tabs]").forEach(function (bar) {
    bar.querySelectorAll(".tab").forEach(function (btn) {
      btn.addEventListener("click", function () {
        bar.querySelectorAll(".tab").forEach(function (b) { b.classList.remove("active"); });
        document.querySelectorAll(".tab-panel").forEach(function (p) { p.classList.remove("active"); });
        btn.classList.add("active");
        document.getElementById(btn.dataset.target).classList.add("active");
      });
    });
  });

  // 2) Click a table header to sort that column
  document.querySelectorAll("table.sortable").forEach(function (table) {
    table.querySelectorAll("thead th").forEach(function (th, col) {
      th.addEventListener("click", function () {
        var tbody = table.querySelector("tbody");
        var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr:not(.muted-row)"));
        var asc = th.dataset.dir !== "asc";
        table.querySelectorAll("th").forEach(function (h) { delete h.dataset.dir; });
        th.dataset.dir = asc ? "asc" : "desc";
        rows.sort(function (a, b) {
          var x = a.children[col].textContent.trim(), y = b.children[col].textContent.trim();
          var nx = parseFloat(x.replace(/[,%]/g, "")), ny = parseFloat(y.replace(/[,%]/g, ""));
          var result = (!isNaN(nx) && !isNaN(ny)) ? nx - ny : x.localeCompare(y);
          return asc ? result : -result;
        });
        rows.forEach(function (r) { tbody.appendChild(r); });
      });
    });
  });

  // 3) Association rules filter
  var rulesTable = document.getElementById("rules-table");
  if (rulesTable) {
    var conf = document.getElementById("f-conf"), lift = document.getElementById("f-lift"),
        text = document.getElementById("f-text"), count = document.getElementById("rule-count");
    var applyFilter = function () {
      var shown = 0, query = text.value.toLowerCase();
      rulesTable.querySelectorAll("tbody tr").forEach(function (row) {
        var ok = parseFloat(row.dataset.conf) >= (parseFloat(conf.value) || 0) &&
                 parseFloat(row.dataset.lift) >= (parseFloat(lift.value) || 0) &&
                 row.textContent.toLowerCase().indexOf(query) !== -1;
        row.style.display = ok ? "" : "none";
        if (ok) shown++;
      });
      count.textContent = shown + " rules shown";
    };
    [conf, lift, text].forEach(function (el) { el.addEventListener("input", applyFilter); });
    applyFilter();
  }

  // 4) Show slider values on the prediction form
  document.querySelectorAll(".slider-row input[type=range]").forEach(function (slider) {
    var out = slider.parentElement.querySelector("output");
    slider.addEventListener("input", function () { out.textContent = slider.value; });
  });

  // 5) Button feedback while predicting
  var form = document.getElementById("predict-form");
  if (form) {
    form.addEventListener("submit", function () {
      var btn = document.getElementById("predict-btn");
      btn.disabled = true;
      btn.textContent = "Predicting...";
    });
  }

  // 6) Scroll to the result after a prediction
  var result = document.querySelector(".result");
  if (result) result.scrollIntoView({ behavior: "smooth", block: "start" });
});
