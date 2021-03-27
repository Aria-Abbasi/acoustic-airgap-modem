import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { App } from "./App";

afterEach(() => cleanup());

describe("console smoke", () => {
  it("renders both panels and the transmit controls", () => {
    render(<App />);
    expect(screen.getByRole("heading", { name: /acoustic air-gap modem/i })).toBeTruthy();
    expect(screen.getByRole("button", { name: /broadcast burst/i })).toBeTruthy();
    expect(screen.getByRole("button", { name: /download wav/i })).toBeTruthy();
    expect(screen.getByLabelText(/payload/i)).toBeTruthy();
  });

  it("renders the spectrum canvas and the capture input", () => {
    render(<App />);
    expect(screen.getByRole("img", { name: /spectrum waterfall/i })).toBeTruthy();
    expect(screen.getByLabelText(/drop or choose a capture wav/i)).toBeTruthy();
  });

  it("publishes the debug hook", () => {
    render(<App />);
    const debug = (window as unknown as { __MODEM__: { state: string } }).__MODEM__;
    expect(debug.state).toBe("idle");
  });
});
