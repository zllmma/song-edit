import { createRouter, createWebHistory } from 'vue-router'
import UploadView from '../views/UploadView.vue'
import EditorView from '../views/EditorView.vue'

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    {
      path: '/',
      name: 'upload',
      component: UploadView,
    },
    {
      path: '/editor',
      redirect: '/',
    },
    {
      path: '/editor/:songId',
      name: 'editor',
      component: EditorView,
    },
  ],
})

export default router
