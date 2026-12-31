import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

const SITE_URL = process.env.NEXT_PUBLIC_SITE_URL;
const PUBLIC_SITE = Boolean(process.env.NEXT_PUBLIC_HAZARDMAP_MODULES);
const DESCRIPTION = PUBLIC_SITE
  ? "Live public data on wildfire, storm and flood hazards in California: rain, rivers, coast, road closures, burn-scar debris flows, fire hazard and fire weather. A non-commercial research project."
  : "Live public data on wildfire, storm and flood hazards in California, and an evaluation of AI models on real fires.";

export const metadata: Metadata = {
  ...(SITE_URL ? { metadataBase: new URL(SITE_URL) } : {}),
  title: "Natural Hazards AI: wildfire, storm and flood map",
  description: DESCRIPTION,
  openGraph: {
    title: "Natural Hazards AI: wildfire, storm and flood map",
    description: DESCRIPTION,
    type: "website",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
