import type { Metadata, Viewport } from "next";
import { Instrument_Sans } from "next/font/google";
import "./globals.css";

const sans = Instrument_Sans({
  subsets: ["latin"],
  axes: ["wdth"],
  variable: "--font-sans",
  display: "swap",
});

export const metadata: Metadata = {
  title: "DexWM: cross-embodiment world models for dexterous hands",
  description:
    "A reproduction study of Scaling Cross-Embodiment World Models for Dexterous Manipulation: one learned dynamics model, two robot hands, prediction and planning in simulation.",
};

export const viewport: Viewport = {
  themeColor: "#121418",
  colorScheme: "dark",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={sans.variable}>
      <body>{children}</body>
    </html>
  );
}
