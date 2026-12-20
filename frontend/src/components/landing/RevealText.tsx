"use client";

import { motion } from "framer-motion";
import type { ReactNode } from "react";

interface LetterBlurRevealProps {
  text: string;
  className?: string;
  delay?: number;
  immediate?: boolean;
}

export function LetterBlurReveal({
  text,
  className = "",
  delay = 0,
  immediate = false,
}: LetterBlurRevealProps) {
  const letters = Array.from(text);

  return (
    <span className={`inline-flex flex-wrap ${className}`} aria-label={text}>
      {letters.map((char, idx) => (
        <motion.span
          key={`${char}-${idx}`}
          aria-hidden="true"
          className="inline-block will-change-transform"
          initial={{ opacity: 0, filter: "blur(12px)", y: 50 }}
          {...(immediate
            ? { animate: { opacity: 1, filter: "blur(0px)", y: 0 } }
            : {
                whileInView: { opacity: 1, filter: "blur(0px)", y: 0 },
                viewport: { once: true, amount: 0.35 },
              })}
          transition={{
            duration: 0.65,
            delay: delay + idx * 0.035,
            ease: [0.22, 1, 0.36, 1],
          }}
        >
          {char === " " ? "\u00A0" : char}
        </motion.span>
      ))}
    </span>
  );
}

interface ClipRevealProps {
  children: ReactNode;
  className?: string;
  delay?: number;
  immediate?: boolean;
}

export function ClipReveal({
  children,
  className = "",
  delay = 0,
  immediate = false,
}: ClipRevealProps) {
  return (
    <div className={`overflow-hidden ${className}`}>
      <motion.div
        initial={{ clipPath: "inset(0 0 100% 0)", scale: 1.15, opacity: 0.35 }}
        {...(immediate
          ? {
              animate: {
                clipPath: "inset(0 0 0% 0)",
                scale: 1,
                opacity: 1,
              },
            }
          : {
              whileInView: {
                clipPath: "inset(0 0 0% 0)",
                scale: 1,
                opacity: 1,
              },
              viewport: { once: true, amount: 0.25 },
            })}
        transition={{
          duration: 0.78,
          delay,
          ease: [0.22, 1, 0.36, 1],
        }}
      >
        {children}
      </motion.div>
    </div>
  );
}
