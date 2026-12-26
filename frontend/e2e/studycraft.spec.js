import { test, expect } from '@playwright/test';
import path from 'node:path';
import fs from 'node:fs';

const SCREENSHOT_DIR = path.resolve(process.cwd(), '..', 'docs', 'screenshots');
const SAMPLE_PDF_PATH = process.env.E2E_SAMPLE_PDF || path.resolve(process.cwd(), 'e2e', 'sample_e2e.pdf');

test.beforeAll(async ({ request }) => {
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
  const apiBase = (process.env.E2E_BACKEND_URL || 'http://127.0.0.1:8012') + '/api';
  const res = await request.get(`${apiBase}/documents`);
  if (res.ok()) {
    const docs = await res.json();
    for (const d of docs) {
      if (String(d.filename || '').includes('sample_e2e')) {
        await request.delete(`${apiBase}/documents/${d.id}`);
      }
    }
  }
});

test.describe('StudyCraft AI — Phase 8 Comprehensive Browser E2E', () => {
  test('full student workflow, responsive checks, accessibility & screenshots', async ({ page }) => {
    const consoleErrors = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const txt = msg.text();
        // Ignore expected network mock / favicon errors
        if (!txt.includes('favicon')) consoleErrors.push(txt);
      }
    });

    // 1. Desktop startup, health indicator, clean empty state
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/');
    await expect(page.getByText('StudyCraft AI', { exact: true })).toBeVisible();
    await expect(page.getByText('Online', { exact: true })).toBeVisible();

    // Confirm old "Suggested topics" is gone
    await expect(page.getByText(/suggested topics/i)).toHaveCount(0);

    // Confirm Simple Mode hides advanced RAG toggles by default
    await expect(page.getByText('Query optimisation')).toHaveCount(0);

    // Check dark theme screenshot (empty library)
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '01_desktop_dark_home.png'), fullPage: false });

    // 2a. Invalid non-PDF file rejected client-side before upload
    const invalidTxtPath = path.resolve(process.cwd(), 'e2e', 'invalid_sample.txt');
    fs.writeFileSync(invalidTxtPath, 'not a pdf', 'utf8');
    const fileInput = page.locator('input[type="file"]');
    await fileInput.setInputFiles(invalidTxtPath);
    await expect(page.getByText(/is not a valid pdf file/i)).toBeVisible();
    fs.unlinkSync(invalidTxtPath);

    // 2b. Upload real synthetic PDF (if present)
    expect(fs.existsSync(SAMPLE_PDF_PATH), `Sample PDF missing: ${SAMPLE_PDF_PATH}`).toBe(true);
    await fileInput.setInputFiles(SAMPLE_PDF_PATH);
    await expect(page.getByRole('button', { name: /upload selected pdf/i })).toBeVisible();
    await page.getByRole('button', { name: /upload selected pdf/i }).click();
    await expect(page.getByText(/uploaded & indexed/i)).toBeVisible({ timeout: 45000 });
    await expect(page.getByText(/sample[\s_]e2e/i).first()).toBeVisible();

    // 3. Duplicate upload detection
    await fileInput.setInputFiles(SAMPLE_PDF_PATH);
    await page.getByRole('button', { name: /upload selected pdf/i }).click();
    await expect(page.getByText(/duplicate textbook detected/i)).toBeVisible({ timeout: 30000 });
    await page.getByRole('button', { name: /open .*sample/i }).click();

    // 4. Expand textbook metadata details & library filter
    await page.getByLabel(/toggle details for/i).first().click();
    await expect(page.getByRole('link', { name: /open pdf/i })).toBeVisible();
    await expect(page.getByRole('button', { name: /reprocess figures/i })).toBeVisible();
    const filterInput = page.getByLabel('Filter textbooks');
    await filterInput.fill('nonexistent_xyz_title');
    await expect(page.getByText(/no textbooks match/i)).toBeVisible();
    await filterInput.fill('');

    // 5. All 7 answer modes selectable
    for (const label of ['Standard Notes', '2-Mark', '5-Mark', '10-Mark', 'Concept Explain', 'Quick Revision', 'Comparison']) {
      await page.getByRole('radio', { name: label, exact: true }).click();
      await expect(page.getByRole('radio', { name: label, exact: true })).toHaveAttribute('aria-checked', 'true');
    }
    await page.getByRole('radio', { name: 'Comparison', exact: true }).click();

    // 6. Advanced Settings drawer + Settings modal (Escape close, masked key not persisted!)
    await page.getByRole('button', { name: /advanced settings/i }).click();
    await expect(page.getByText('Query optimisation')).toBeVisible();
    await page.getByRole('button', { name: /open settings and privacy/i }).click();
    const dialog = page.getByRole('dialog');
    await expect(dialog).toBeVisible();
    await page.getByLabel(/custom api key/i).fill('sk-test-session-only-value');
    const storedLs = await page.evaluate(() => JSON.stringify(localStorage));
    const storedSs = await page.evaluate(() => JSON.stringify(sessionStorage));
    expect(storedLs).not.toContain('sk-test-session-only-value');
    expect(storedSs).not.toContain('sk-test-session-only-value');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '02_settings_privacy_modal.png'), fullPage: false });
    await page.keyboard.press('Escape');
    await expect(dialog).toHaveCount(0);

    // 7. Real Search across Dense, Sparse, and Hybrid
    const qBox = page.locator('#study-question-input');
    await qBox.fill('TCP three-way handshake');
    for (const strat of ['Keyword Search', 'Semantic Search', 'Hybrid Search']) {
      await page.getByRole('radio', { name: strat, exact: true }).click();
      await page.getByRole('button', { name: 'Search', exact: true }).click();
      await expect(page.getByText(/matching excerpt/i)).toBeVisible({ timeout: 25000 });
    }
    // Expand ranking diagnostics
    await page.getByText(/ranking signals & chunk metadata/i).first().click();
    await expect(page.getByText(/not factual accuracy percentages/i).first()).toBeVisible();

    // 8. Mocked Gemini Notes Generation (Markdown table + KaTeX math + citation + advisory NLI)
    await page.route('**/api/notes/generate', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          topic: 'Compare TCP and UDP',
          answer_mode: 'comparison',
          prompt_version: 'phase4-v1',
          document_id: 'mock_doc',
          document_name: 'sample_e2e.pdf',
          source_pages: [1, 2],
          source_references: [
            { source_id: 'SRC-1', document_id: 'mock_doc', document_name: 'phase8_e2e_sample.pdf', page_number: 1, printed_page_label: '1', excerpt: 'TCP provides reliable ordered byte-stream delivery using a three-way handshake.' },
          ],
          retrieved_chunks_count: 2,
          notes_markdown: '## Comparison\n\n| Feature | TCP | UDP |\n| --- | --- | --- |\n| Reliability | Reliable [SRC-1] | Best-effort |\n| Header | 20 bytes | 8 bytes |\n\nEfficiency formula: $E = \\frac{1}{1 + 2a}$.',
          sections: null,
          retrieved_chunks: [
            { chunk_id: 'chk_1', document_id: 'mock_doc', document_name: 'phase8_e2e_sample.pdf', page_number: 1, text: 'TCP provides reliable ordered byte-stream delivery using a three-way handshake.' },
          ],
          textbook_images: [],
          web_images: [],
          retrieval_strategy: 'hybrid',
          model_used: 'mocked-gemini-e2e',
          word_count: 24,
          validation_status: 'valid',
          validation_warnings: [],
          citation_verification: {
            enabled: true,
            status: 'verified',
            summary: { total_claims: 1, supported: 1, unsupported: 0, contradicted: 0, uncertain: 0, missing_citation: 0, invalid_citation: 0, verification_coverage: 1.0 },
            claims: [
              { claim_id: 'C1', text: 'TCP provides reliable ordered delivery.', status: 'supported', source_ids: ['SRC-1'], note: 'Model-assessed support (advisory only).' },
            ],
            disclaimer: 'Advisory local NLI verification; neutral does not prove a claim is false.',
          },
        }),
      });
    });

    await qBox.fill('Compare TCP and UDP');
    await page.getByRole('button', { name: 'Generate Notes', exact: true }).click();
    await expect(page.getByText('Best-effort')).toBeVisible({ timeout: 20000 });
    // Confirm KaTeX actually rendered math DOM!
    await expect(page.locator('.katex').first()).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '03_notes_table_katex_dark.png'), fullPage: false });

    // Light theme screenshot (wait for CSS color transitions to settle)
    await page.getByRole('button', { name: /switch to light mode/i }).click();
    await page.waitForTimeout(450);
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '04_notes_light_theme.png'), fullPage: false });

    // 9. Diagrams Gallery + Image Lightbox + Consent Enforcement
    await page.getByRole('tab', { name: /diagrams & visuals/i }).click();
    await expect(page.getByText('From your textbook').first()).toBeVisible({ timeout: 20000 });
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '05_diagrams_gallery_light.png'), fullPage: false });

    await page.locator('.diagram-card').first().click();
    const lbDialog = page.getByRole('dialog');
    await expect(lbDialog).toBeVisible();
    await expect(page.getByRole('link', { name: /open pdf page/i })).toBeVisible();
    await page.getByRole('button', { name: /explain this diagram/i }).click();
    const genExplainBtn = page.getByRole('button', { name: /generate explanation/i });
    await expect(genExplainBtn).toBeDisabled();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '06_lightbox_consent_gate.png'), fullPage: false });
    await page.keyboard.press('Escape');
    await expect(lbDialog).toHaveCount(0);

    // 10. Raw Textbook viewer tab
    await page.getByRole('tab', { name: /raw textbook/i }).click();
    await expect(page.getByText(/sample[\s_]e2e\.pdf/i).first()).toBeVisible();

    // 11. Sidebar collapse check
    await page.getByLabel(/collapse textbook library/i).click();
    await expect(page.locator('#library-sidebar')).toBeHidden();
    await page.getByLabel(/expand textbook library/i).click();
    await expect(page.locator('#library-sidebar')).toBeVisible();

    // 12. Responsive overflow checks across all 6 mandated viewports
    for (const vp of [
      { width: 360, height: 740 },
      { width: 390, height: 844 },
      { width: 768, height: 1024 },
      { width: 1024, height: 768 },
      { width: 1440, height: 900 },
      { width: 1920, height: 1080 },
    ]) {
      await page.setViewportSize(vp);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      expect(overflow, `Horizontal overflow at ${vp.width}px: ${overflow}px`).toBeLessThanOrEqual(4);
      if (vp.width === 390) {
        await page.screenshot({ path: path.join(SCREENSHOT_DIR, '07_mobile_390px.png'), fullPage: false });
      }
      if (vp.width === 768) {
        await page.screenshot({ path: path.join(SCREENSHOT_DIR, '08_tablet_768px.png'), fullPage: false });
      }
    }

    // 13. Security: Mocked unsafe HTML/Markdown output must NOT execute script or emit javascript: links
    await page.unroute('**/api/notes/generate');
    await page.route('**/api/notes/generate', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          topic: 'XSS safety test',
          answer_mode: 'standard',
          prompt_version: 'phase4-v1',
          document_id: 'mock_doc',
          document_name: 'sample_e2e.pdf',
          source_pages: [1],
          source_references: [],
          retrieved_chunks_count: 1,
          notes_markdown: '## Definition\n\nSafe text <script>window.__xss_executed=true;</script> <img src="x" onerror="window.__xss_executed=true" /> [Bad link](javascript:alert(1))',
          sections: null,
          retrieved_chunks: [],
          textbook_images: [],
          web_images: [],
          retrieval_strategy: 'hybrid',
          model_used: 'mocked-xss-test',
          word_count: 12,
          validation_status: 'valid',
          validation_warnings: [],
        }),
      });
    });
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.getByRole('tab', { name: /exam notes/i }).click();
    await qBox.fill('XSS safety test');
    await page.getByRole('button', { name: 'Generate Notes', exact: true }).click();
    await expect(page.getByText(/Safe text/)).toBeVisible({ timeout: 10000 });
    const xssResult = await page.evaluate(() => ({
      executed: Boolean(window.__xss_executed),
      scriptTags: document.querySelectorAll('.exam-notes-view script, .notes-section-body script').length,
      jsLinks: document.querySelectorAll('a[href^="javascript:" i]').length,
    }));
    expect(xssResult).toEqual({ executed: false, scriptTags: 0, jsLinks: 0 });

    // 14. Security/Reliability: Mocked Gemini 429 error preserves student's question
    await page.unroute('**/api/notes/generate');
    await page.route('**/api/notes/generate', async (route) => {
      await route.fulfill({
        status: 429,
        contentType: 'application/json',
        body: JSON.stringify({ detail: 'Rate limit exceeded for notes_generate. Please retry in 30 seconds.' }),
      });
    });
    await qBox.fill('Explain congestion control window');
    await page.getByRole('button', { name: 'Generate Notes', exact: true }).click();
    await expect(page.getByText(/rate limit exceeded/i)).toBeVisible({ timeout: 10000 });
    await expect(qBox).toHaveValue('Explain congestion control window');

    // 15. Delete synthetic textbook & confirm cleanup
    await page.getByLabel(/delete sample/i).first().click();
    await page.locator('button[aria-label^="Confirm delete"]').click();
    await expect(page.getByText(/no documents uploaded yet/i)).toBeVisible({ timeout: 15000 });

    // No unexpected console errors (allow only the intentional mocked 429 status log)
    const unexpectedErrors = consoleErrors.filter((txt) => !txt.includes('status of 429'));
    expect(unexpectedErrors).toEqual([]);
  });

  test('backend unavailable shows clear error banner', async ({ page }) => {
    await page.route('**/api/documents', (route) => route.abort('connectionrefused'));
    await page.route('**/api/health', (route) => route.abort('connectionrefused'));
    await page.goto('/');
    await expect(page.getByText(/could not connect to fastapi backend/i)).toBeVisible({ timeout: 10000 });
  });
});
