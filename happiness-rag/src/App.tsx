import { useState } from 'react'
// import heroImg from './assets/hero.png'
import dragonFace from './assets/dragon_face.svg'
import './App.css'

function App() {
  const [count, setCount] = useState(0)

  return (
    <>
      <section id="center">
        <div className="hero">
          <img src={dragonFace} className="base" width="170" height="179" alt="" />
        </div>
        <div>
          <h1>Welcome to Raggedy.</h1>
          <p className="text-center">
            A place to explore and learn.
          </p>
        </div>
        <button
          type="button"
          className="counter"
          onClick={() => setCount((count) => count + 1)}
        >
          Count is {count}
        </button>
      </section>

      <div className="relative w-full before:absolute before:-top-[4.5px] before:left-0 before:border-[5px] before:border-solid before:border-transparent before:border-l-[var(--border)] before:content-[''] after:absolute after:-top-[4.5px] after:right-0 after:border-[5px] after:border-solid after:border-transparent after:border-r-[var(--border)] after:content-['']"></div>

      <section id="next-steps">
        <div id="docs">
          {/* <svg className="icon" role="presentation" aria-hidden="true">
            <use href="/icons.svg#documentation-icon"></use>
          </svg> */}
          <h2>Documentation</h2>
          <p>Your questions, answered</p>
        </div>
        <div id="social">
          {/* <svg className="icon" role="presentation" aria-hidden="true">
            <use href="/icons.svg#social-icon"></use>
          </svg> */}
          <h2>Connect with us</h2>
          <p>Join the Raggedy community</p>
          <ul>
            {/* <li>
              <a href="https://github.com/vitejs/vite" target="_blank">
                <svg
                  className="button-icon"
                  role="presentation"
                  aria-hidden="true"
                >
                  <use href="/icons.svg#github-icon"></use>
                </svg>
                GitHub
              </a>
            </li>
            <li>
              <a href="https://chat.vite.dev/" target="_blank">
                <svg
                  className="button-icon"
                  role="presentation"
                  aria-hidden="true"
                >
                  <use href="/icons.svg#discord-icon"></use>
                </svg>
                Discord
              </a>
            </li> */}
          </ul>
        </div>
      </section>

      <div className="relative w-full before:absolute before:-top-[4.5px] before:left-0 before:border-[5px] before:border-solid before:border-transparent before:border-l-[var(--border)] before:content-[''] after:absolute after:-top-[4.5px] after:right-0 after:border-[5px] after:border-solid after:border-transparent after:border-r-[var(--border)] after:content-['']"></div>
      {/* <section className="h-12 border-t border-[var(--border)] min-[1025px]:h-[88px]"></section> */}
    </>
  )
}

export default App
