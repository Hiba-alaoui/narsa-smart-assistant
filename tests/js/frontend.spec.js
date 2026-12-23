
const { test, expect } = require("@playwright/test");
const fs = require("node:fs");
const path = require("node:path");
const v8toIstanbul = require("v8-to-istanbul");
const { createCoverageMap } = require("istanbul-lib-coverage");
const { createContext } = require("istanbul-lib-report");
const reports = require("istanbul-reports");

const ROOT = path.resolve(__dirname, "../..");
const WEB = path.join(ROOT, "frontend", "web");
const APP = path.join(WEB, "app.js");
const BASE = "http://localhost:8765";
const coverageMap = createCoverageMap({});

const reference = "PARC-2026-ABC234";

const journey = {
  reference,
  title: "Renouvellement du permis",
  summary: "Préparer les documents nécessaires",
  goal: "Renouveler mon permis",
  progress: 0,
  completed_count: 0,
  total_steps: 1,
  steps: [
    {
      index: 0,
      title: "Préparer le dossier",
      detail: "Rassembler les documents.",
      done: false,
      documents: ["Pièce identité"],
      forms: [],
      links: [],
    },
  ],
};

test.beforeEach(async ({ page }) => {
  await page.coverage.startJSCoverage({
    resetOnNavigation: false,
  });

  await page.emulateMedia({ reducedMotion: "reduce" });

  await page.addInitScript(() => {
    if (!localStorage.getItem("narsa-consent")) {
      localStorage.setItem("narsa-consent", "refused");
    }
  });

  await page.route("**/*", async (route) => {
    const url = new URL(route.request().url());
    const pathname = url.pathname;

    if (url.origin !== BASE) {
      return route.abort();
    }

    const responses = {
      "/health": { generation_enabled: true },
      "/stats": {
        complaints_treated: 10,
        conversations: 20,
        sourced_rate: 95,
      },
      "/privacy": {
        conversation_retention_days: 30,
        complaint_retention_days: 730,
        contact: "test@example.invalid",
      },
      "/journeys/catalogue": {
        journeys: [
          {
            journey_key: "permis",
            title: journey.title,
            total_steps: 1,
          },
        ],
      },
      "/journeys/plan": {
        detected: true,
        journey,
      },
      "/journeys/start/permis": journey,
      ["/journeys/" + reference]: journey,
      ["/journeys/" + reference + "/steps/0"]: {
        ...journey,
        progress: 100,
        completed_count: 1,
        steps: [{ ...journey.steps[0], done: true }],
      },
      "/ask": {
        answer: "Voici votre réponse de test.",
        status: "local_response",
        related_questions: ["Quels documents préparer ?"],
      },
      "/complaints/categories": {
        categories: [
          { value: "permis", label: "Permis de conduire" },
        ],
      },
      "/complaints": {
        reference: "NARSA-2026-ABC234",
      },
      "/admin/login": {
        access_token: "fake-test-token",
        display_name: "Agent Test",
      },
    };

    if (Object.hasOwn(responses, pathname)) {
      return route.fulfill({ json: responses[pathname] });
    }

    if (pathname === "/complaints/track") {
      return route.fulfill({
        status: 404,
        json: { detail: "Réclamation introuvable." },
      });
    }

    if (pathname === "/admin/dashboard") {
      return route.fulfill({
        status: 500,
        json: { detail: "<b>Erreur de test</b>" },
      });
    }

    const filename =
      pathname === "/" ? "index.html" : pathname.slice(1);

    const file = path.resolve(WEB, filename);

    if (
      file.startsWith(WEB + path.sep) &&
      fs.existsSync(file) &&
      fs.statSync(file).isFile()
    ) {
      return route.fulfill({ path: file });
    }

    return route.fulfill({
      status: 404,
      json: { detail: "Route de test inconnue" },
    });
  });
});

test.afterEach(async ({ page }) => {
  const entries = await page.coverage.stopJSCoverage();

  for (const entry of entries) {
    if (new URL(entry.url).pathname !== "/app.js") {
      continue;
    }

    const converter = v8toIstanbul(APP, 0, {
      source: entry.source,
    });

    await converter.load();
    converter.applyCoverage(entry.functions);
    coverageMap.merge(converter.toIstanbul());
  }
});

test.afterAll(() => {
  expect(coverageMap.files().length).toBeGreaterThan(0);

  const context = createContext({
    dir: path.join(ROOT, "qa-out", "js-coverage"),
    coverageMap,
  });

  reports.create("lcovonly", {
    projectRoot: ROOT,
  }).execute(context);

  reports.create("text-summary").execute(context);

  console.log("Rapport LCOV genere.");
});

test("Accueil et identifiant de session", async ({ page }) => {
  await page.goto(BASE + "/#/accueil");

  await expect(page.locator("#page-accueil")).toBeVisible();

  await expect(page.locator("#api-status")).toContainText(
    "Assistant disponible"
  );

  const sessionId = await page.evaluate(() =>
    localStorage.getItem("narsa-session-id")
  );

  expect(sessionId).toMatch(/^web-[a-f0-9]{32}$/);
});

test("Gestion du consentement", async ({ page }) => {
  await page.goto(BASE + "/#/confidentialite");

  await page.locator(
    '#page-confidentialite [data-consent="accepted"]'
  ).click();

  await expect(page.locator("#consent-state")).toContainText(
    "Vous avez accepté"
  );

  expect(await page.evaluate(() =>
    localStorage.getItem("narsa-consent")
  )).toBe("accepted");
});

test("Envoi de question et question liee", async ({ page }) => {
  await page.goto(BASE + "/#/assistant");

  await page.locator("#chat-input").fill("Renouveler mon permis");
  await page.locator("#chat-send").click();

  await expect(page.locator("#chat-messages")).toContainText(
    "Voici votre réponse de test."
  );

  await page.locator("[data-related]").first().click();

  await expect(page.locator(".msg--user")).toHaveCount(2);
  await expect(page.locator("#chat-send")).toBeEnabled();
});

test("Construction du parcours", async ({ page }) => {
  await page.goto(BASE + "/#/accueil");

  await page.locator("#problem-input").fill("Renouveler mon permis");

  await page.locator(
    '#problem-form button[type="submit"]'
  ).click();

  await expect(page.locator("#journey-container")).toContainText(
    reference
  );

  expect(await page.evaluate(() =>
    localStorage.getItem("narsa-journey")
  )).toBe(reference);

  await page.locator("[data-step-toggle]").first().click();

  await expect(page.locator(".progress__label")).toContainText("1/1");
});

test("Reprendre un parcours existant", async ({ page }) => {
  await page.goto(BASE + "/#/parcours");

  await page.locator("#journey-reference").fill(
    reference.toLowerCase()
  );

  await page.locator(
    '#journey-resume button[type="submit"]'
  ).click();

  await expect(page.locator("#journey-container")).toContainText(
    reference
  );

  expect(await page.evaluate(() =>
    localStorage.getItem("narsa-journey")
  )).toBe(reference);
});

test("Reference de parcours invalide", async ({ page }) => {
  let requested = false;

  await page.route("**/journeys/INVALID", async (route) => {
    requested = true;

    await route.fulfill({
      status: 404,
      json: { detail: "Reference invalide" },
    });
  });

  await page.addInitScript(() => {
    localStorage.setItem("narsa-journey", "INVALID");
  });

  await page.goto(BASE + "/#/parcours");

  await expect(page.locator("#journey-empty")).toBeVisible();

  expect(requested).toBe(false);

  expect(await page.evaluate(() =>
    localStorage.getItem("narsa-journey")
  )).toBeNull();
});

test("Choix du catalogue des parcours", async ({ page }) => {
  await page.goto(BASE + "/#/parcours");

  await page.locator('[data-journey="permis"]').click();

  await expect(page.locator("#journey-container")).toContainText(
    reference
  );
});

test("Suivi de reclamation inexistante", async ({ page }) => {
  await page.goto(BASE + "/#/suivi");

  await page.locator("#tracking-reference").fill(
    "NARSA-2026-ABC234"
  );

  await page.locator(
    '#tracking-form input[name="email"]'
  ).fill("test@example.invalid");

  await page.locator(
    '#tracking-form button[type="submit"]'
  ).click();

  await expect(page.locator("#tracking-error")).toContainText(
    "Réclamation introuvable."
  );
});

test("Protection du tableau de bord et affichage securise", async ({
  page,
}) => {
  await page.goto(BASE + "/#/dashboard");

  await expect(page.locator("#page-admin")).toBeVisible();

  await page.locator(
    '#login-form input[name="username"]'
  ).fill("test");

  await page.locator(
    '#login-form input[name="password"]'
  ).fill("fake-password");

  await page.locator(
    '#login-form button[type="submit"]'
  ).click();

  await expect(page.locator("#page-dashboard")).toBeVisible();

  await expect(page.locator("#kpis")).toContainText(
    "<b>Erreur de test</b>"
  );

  await expect(page.locator("#kpis b")).toHaveCount(0);
});
