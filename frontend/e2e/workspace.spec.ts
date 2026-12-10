import { expect, test } from '@playwright/test';
import path from 'node:path';

test('sample PDFs, keyboard question, citations, follow-up, export and reset', async ({ page }, info) => {
  await page.goto('/');
  await expect(page.getByRole('heading', { name: 'Ask the documents' })).toBeVisible();
  await expect(page.getByLabel('Ask a question about your PDFs')).toBeDisabled();
  await page.screenshot({ path: `../docs/screenshots/${info.project.name}-empty.png`, fullPage: true });
  await page.getByRole('button', { name: 'Try the sample reports' }).focus();
  await page.keyboard.press('Enter');
  await expect(page.getByRole('heading', { name: 'What would you like to find?' })).toBeVisible();
  await expect(page.locator('.file-row')).toHaveCount(2);
  const question = page.getByLabel('Ask a question about your PDFs');
  await question.fill('What was the measured pH?');
  await question.press('Enter');
  const citation = page.locator('.citation summary').first();
  await expect(citation).toContainText('water_quality_sample.pdf');
  await citation.focus();
  await page.keyboard.press('Enter');
  await expect(page.locator('.citation blockquote').first()).toBeVisible();
  await expect(page.locator('.citation blockquote').first()).toContainText('7.2');
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: `../docs/screenshots/${info.project.name}-evidence.png`, fullPage: true });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBeTruthy();
  await question.fill('And what does it recommend?');
  await question.press('Enter');
  await expect(page.locator('.message.assistant')).toHaveCount(2);
  await page.locator('.retrieval-trace summary').last().click();
  await expect(page.getByText('local conversation context')).toBeVisible();
  await question.fill('What is the secret launch code?');
  await question.press('Enter');
  await expect(page.getByText("I couldn't find enough evidence in the uploaded PDFs to answer that question.")).toBeVisible();
  const downloadPromise = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Export chat' }).click();
  expect((await downloadPromise).suggestedFilename()).toBe('pdf-chat-transcript.txt');
  await page.getByRole('button', { name: 'Reset session' }).click();
  await expect(page.getByRole('button', { name: 'Try the sample reports' })).toBeVisible();
  await expect(question).toBeDisabled();
});

test('real upload rejects unreadable content, then indexes multiple PDFs', async ({ page }) => {
  await page.goto('/');
  await page.locator('#pdf-files').setInputFiles({ name: 'broken.pdf', mimeType: 'application/pdf', buffer: Buffer.from('not a PDF') });
  await expect(page.getByRole('alert')).toContainText('broken.pdf');
  await page.locator('#pdf-files').setInputFiles([
    path.resolve('../samples/water_quality_sample.pdf'),
    path.resolve('../samples/energy_audit_sample.pdf'),
  ]);
  await expect(page.locator('.file-row')).toHaveCount(2);
  await page.getByLabel('Ask a question about your PDFs').fill('How much electricity was used?');
  await page.getByRole('button', { name: 'Send question' }).click();
  await expect(page.locator('.citation summary').first()).toContainText('energy_audit_sample.pdf');
  await page.getByRole('button', { name: 'Reset session' }).click();
});

test('loading and API unavailable states are visible', async ({ page }) => {
  await page.route('**/health/ready', route => route.fulfill({ status: 503, json: { detail: 'Unavailable' } }));
  await page.goto('/');
  await expect(page.getByRole('alert')).toContainText('API could not be reached');
  let finish!: () => void;
  const gate = new Promise<void>(resolve => { finish = resolve; });
  await page.route('**/api/demo', async route => {
    await gate;
    await route.fulfill({ status: 503, json: { detail: 'The demo is at capacity.' } });
  });
  await page.getByRole('button', { name: 'Try the sample reports' }).click();
  await expect(page.getByText('Preparing your documents')).toBeVisible();
  await expect(page.getByRole('button', { name: 'Reset session' })).toBeDisabled();
  finish();
  await expect(page.getByRole('alert')).toContainText('at capacity');
});
