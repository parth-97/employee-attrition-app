(function () {
  "use strict";

  const API_BASE_URL = (window.APP_CONFIG && window.APP_CONFIG.API_BASE_URL) || "http://127.0.0.1:8000";

  const form = document.getElementById("predictionForm");
  const submitBtn = document.getElementById("submitBtn");
  const submitBtnText = document.getElementById("submitBtnText");
  const submitSpinner = document.getElementById("submitSpinner");
  const loadExampleBtn = document.getElementById("loadExampleBtn");
  const formError = document.getElementById("formError");

  const resultCard = document.getElementById("resultCard");
  const apiErrorCard = document.getElementById("apiErrorCard");
  const apiErrorMessage = document.getElementById("apiErrorMessage");

  const modelStatus = document.getElementById("modelStatus");
  const modelStatusText = document.getElementById("modelStatusText");

  const EXAMPLE_PROFILE = {
    age: 45,
    dailyRate: 250,
    distanceFromHome: 22,
    jobLevel: 1,
    monthlyRate: 22000,
    overtime: "Yes",
    yearsAtCompany: 1,
    totalWorkingYears: 2,
    maritalStatus: "Single",
    stockOptionLevel: 0,
  };

  const FIELD_LABELS = {
    age: "Age",
    dailyRate: "Daily Rate",
    distanceFromHome: "Distance From Home",
    jobLevel: "Job Level",
    monthlyRate: "Monthly Rate",
    overtime: "Overtime",
    yearsAtCompany: "Years at Company",
    totalWorkingYears: "Total Working Years",
    maritalStatus: "Marital Status",
    stockOptionLevel: "Stock Option Level",
  };

  const BACKEND_FIELD_MAP = {
    age: "age",
    dailyRate: "daily_rate",
    distanceFromHome: "distance_from_home",
    jobLevel: "job_level",
    monthlyRate: "monthly_rate",
    overtime: "overtime",
    yearsAtCompany: "years_at_company",
    totalWorkingYears: "total_working_years",
    maritalStatus: "marital_status",
    stockOptionLevel: "stock_option_level",
  };

  const FIELD_BOUNDS = {
    age: { min: 18, max: 60 },
    dailyRate: { min: 102, max: 1499 },
    distanceFromHome: { min: 1, max: 29 },
    jobLevel: { min: 1, max: 5 },
    monthlyRate: { min: 2094, max: 26999 },
    yearsAtCompany: { min: 0, max: 40 },
    totalWorkingYears: { min: 0, max: 40 },
    stockOptionLevel: { min: 0, max: 3 },
  };

  function checkModelStatus() {
    fetch(API_BASE_URL + "/health")
      .then((res) => {
        if (!res.ok) throw new Error("Health check failed");
        return res.json();
      })
      .then((data) => {
        if (data.model_loaded) {
          modelStatus.classList.add("is-online");
          modelStatus.classList.remove("is-offline");
          modelStatusText.textContent = "Model online";
        } else {
          modelStatus.classList.add("is-offline");
          modelStatusText.textContent = "Model not loaded";
        }
      })
      .catch(() => {
        modelStatus.classList.add("is-offline");
        modelStatusText.textContent = "API unreachable";
      });
  }

  function clearFieldErrors() {
    document.querySelectorAll(".field__error").forEach((el) => (el.textContent = ""));
    document.querySelectorAll(".field").forEach((el) => el.classList.remove("has-error"));
    formError.textContent = "";
  }

  function setFieldError(fieldName, message) {
    const errorEl = document.getElementById("error-" + fieldName);
    const inputEl = document.getElementById(fieldName);
    const fieldEl = inputEl ? inputEl.closest(".field") : null;
    if (errorEl) errorEl.textContent = message;
    if (fieldEl) fieldEl.classList.add("has-error");
  }

  function readFormValues() {
    return {
      age: Number(document.getElementById("age").value),
      dailyRate: Number(document.getElementById("dailyRate").value),
      distanceFromHome: Number(document.getElementById("distanceFromHome").value),
      jobLevel: Number(document.getElementById("jobLevel").value),
      monthlyRate: Number(document.getElementById("monthlyRate").value),
      overtime: document.getElementById("overtime").value,
      yearsAtCompany: Number(document.getElementById("yearsAtCompany").value),
      totalWorkingYears: Number(document.getElementById("totalWorkingYears").value),
      maritalStatus: document.getElementById("maritalStatus").value,
      stockOptionLevel: Number(document.getElementById("stockOptionLevel").value),
    };
  }

  function validateClientSide(values) {
    let isValid = true;

    Object.entries(FIELD_BOUNDS).forEach(([field, bounds]) => {
      const value = values[field];
      if (Number.isNaN(value) || value < bounds.min || value > bounds.max) {
        setFieldError(field, FIELD_LABELS[field] + " must be between " + bounds.min + " and " + bounds.max + ".");
        isValid = false;
      }
    });

    if (values.yearsAtCompany > values.totalWorkingYears) {
      setFieldError("yearsAtCompany", "Years at company cannot exceed total working years.");
      setFieldError("totalWorkingYears", "Total working years must be at least years at company.");
      formError.textContent = "Please resolve the highlighted fields before submitting.";
      isValid = false;
    }

    return isValid;
  }

  function buildRequestPayload(values) {
    const payload = {};
    Object.keys(BACKEND_FIELD_MAP).forEach(function (frontendKey) {
      payload[BACKEND_FIELD_MAP[frontendKey]] = values[frontendKey];
    });
    return payload;
  }

  function setLoading(isLoading) {
    submitBtn.disabled = isLoading;
    submitSpinner.hidden = !isLoading;
    submitBtnText.textContent = isLoading ? "Predicting\u2026" : "Predict Attrition Risk";
  }

  function riskLevelClass(riskLevel) {
    if (riskLevel === "Low") return "risk-low";
    if (riskLevel === "Medium") return "risk-medium";
    return "risk-high";
  }

  function renderResult(result, submittedValues) {
    apiErrorCard.hidden = true;

    document.getElementById("resultLabel").textContent = result.label;
    document.getElementById("resultProbability").textContent =
      "Estimated probability: " + Math.round(result.attrition_probability * 100) + "%";

    const stamp = document.getElementById("riskStamp");
    stamp.className = "risk-stamp " + riskLevelClass(result.risk_level);
    document.getElementById("riskStampText").textContent = result.risk_level + " Risk";

    document.getElementById("meterFill").style.width = Math.round(result.attrition_probability * 100) + "%";

    document.getElementById("probAttrition").textContent = (result.attrition_probability * 100).toFixed(1) + "%";
    document.getElementById("probStay").textContent = (result.stay_probability * 100).toFixed(1) + "%";

    document.getElementById("resultSummary").textContent = result.summary;
    document.getElementById("resultModelName").textContent = result.model_name;

    const grid = document.getElementById("submittedInfoGrid");
    grid.innerHTML = "";
    Object.keys(FIELD_LABELS).forEach(function (field) {
      const dt = document.createElement("dt");
      dt.textContent = FIELD_LABELS[field];
      const dd = document.createElement("dd");
      dd.textContent = submittedValues[field];
      grid.appendChild(dt);
      grid.appendChild(dd);
    });

    resultCard.hidden = false;
    resultCard.focus({ preventScroll: false });
    resultCard.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderApiError(message) {
    resultCard.hidden = true;
    apiErrorCard.hidden = false;
    apiErrorMessage.textContent = message;
    apiErrorCard.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function handleBackendValidationErrors(errors) {
    if (!Array.isArray(errors)) return;
    errors.forEach(function (err) {
      const loc = err.loc || [];
      const backendField = loc[loc.length - 1];
      const frontendField = Object.keys(BACKEND_FIELD_MAP).find(function (key) {
        return BACKEND_FIELD_MAP[key] === backendField;
      });
      if (frontendField) {
        setFieldError(frontendField, err.msg || "Invalid value.");
      }
    });
    formError.textContent = "Please correct the highlighted fields and try again.";
  }

  async function submitPrediction(event) {
    event.preventDefault();
    clearFieldErrors();

    const values = readFormValues();
    if (!validateClientSide(values)) {
      return;
    }

    setLoading(true);

    try {
      const response = await fetch(API_BASE_URL + "/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildRequestPayload(values)),
      });

      if (response.status === 422) {
        const body = await response.json();
        const errors = body.errors || (body.detail && body.detail.errors) || body.detail;
        handleBackendValidationErrors(errors);
        return;
      }

      if (!response.ok) {
        const body = await response.json().catch(function () { return {}; });
        throw new Error(body.detail || ("Request failed with status " + response.status + "."));
      }

      const result = await response.json();
      renderResult(result, values);
    } catch (err) {
      renderApiError(
        err instanceof TypeError
          ? "Could not connect to the prediction API. Is the backend running?"
          : err.message
      );
    } finally {
      setLoading(false);
    }
  }

  function loadExample() {
    document.getElementById("age").value = EXAMPLE_PROFILE.age;
    document.getElementById("dailyRate").value = EXAMPLE_PROFILE.dailyRate;
    document.getElementById("distanceFromHome").value = EXAMPLE_PROFILE.distanceFromHome;
    document.getElementById("jobLevel").value = EXAMPLE_PROFILE.jobLevel;
    document.getElementById("monthlyRate").value = EXAMPLE_PROFILE.monthlyRate;
    document.getElementById("overtime").value = EXAMPLE_PROFILE.overtime;
    document.getElementById("yearsAtCompany").value = EXAMPLE_PROFILE.yearsAtCompany;
    document.getElementById("totalWorkingYears").value = EXAMPLE_PROFILE.totalWorkingYears;
    document.getElementById("maritalStatus").value = EXAMPLE_PROFILE.maritalStatus;
    document.getElementById("stockOptionLevel").value = EXAMPLE_PROFILE.stockOptionLevel;
    clearFieldErrors();
  }

  form.addEventListener("submit", submitPrediction);
  loadExampleBtn.addEventListener("click", loadExample);
  form.addEventListener("reset", function () {
    clearFieldErrors();
    resultCard.hidden = true;
    apiErrorCard.hidden = true;
  });

  checkModelStatus();
})();
